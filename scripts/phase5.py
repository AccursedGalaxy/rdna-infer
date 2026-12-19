"""Local, single-server evaluation. Run from the repository root."""
import argparse
import gzip
import hashlib
import http.client
from itertools import islice
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
from statistics import median
import subprocess
import time


ROOT = Path("runs/phase5")
MODEL = Path(os.environ.get("RDNA_REFERENCE_MODELS", "models/qwen4-lab"))
DEPTHS = (4096, 16384, 65536, 131072, 204800, 261120)
HOST = "127.0.0.1"


def prepare(retrieval=False, held_out=False, depths=DEPTHS):
    src = ROOT / "upstream/src"
    names = ("context", "graph", "model", "vocab", "kv-cache", "moe-cache", "model-loader",
             "sampler", "batch", "quant", "chat", "adapter")
    files = [src / f"llama-{name}.cpp" for name in names]
    if held_out:
        # New source files and keys, same instructions and marker placement.
        src = ROOT / "upstream/ggml/src"
        files = [src / name for name in ("ggml-vulkan/ggml-vulkan.cpp", "ggml-cpu/ops.cpp",
                                         "ggml-sycl/ggml-sycl.cpp")]
    for variant in (range(3, 6) if held_out else range(3)):
        offset = variant - 3 if held_out else variant * 3
        order = files[offset:] + files[:offset]
        source = b"".join(b"\n// " + f.name.encode() + b"\n" + f.read_bytes() for f in order)
        for depth in depths:
            case = f"{'retrieval' if retrieval else 'code'}-{depth}-{variant}"
            keys = random.Random(f"code-{depth}-{variant}").sample(range(10000, 100000), 3)
            ids = ROOT / (case + ".bin")
            text = subprocess.check_output(
                [ROOT / "context_fixture", "runs/phase1b/tokenizer.bin", str(depth), *map(str, keys), ids,
                 *(["--retrieval"] if retrieval else [])],
                input=source).decode()
            if ids.stat().st_size != depth * 4 or any(text.count(f" = {k}\n") != 1 for k in keys):
                raise ValueError(case)
            row = dict(keys=keys, prompt=text, ids_sha256=hashlib.sha256(ids.read_bytes()).hexdigest())
            (ROOT / (case + ".json")).write_text(json.dumps(row))
            print(case, row["ids_sha256"][:12])


def human():
    with gzip.open(ROOT / "HumanEval.jsonl.gz", "rt") as f:
        return {x["task_id"]: x for x in map(json.loads, f)}


def schema(s):
    s = dict(s)
    if "type" in s:
        t = s.pop("type")
        if t != "any":
            s["type"] = {"dict": "object", "float": "number", "tuple": "array"}.get(t, t)
    if "properties" in s:
        s["properties"] = {k: schema(v) for k, v in s["properties"].items()}
    if "items" in s and isinstance(s["items"], dict):
        s["items"] = schema(s["items"])
    return s


def bfcl(prefix=""):
    file = ROOT / (prefix + "BFCL_v4_simple_python.json")
    return {x["id"]: x for x in map(json.loads, file.read_text().splitlines())}


def cases(suite, depth, variant):
    if suite in ("code", "retrieval"):
        name = f"{suite}-{depth}-{variant}"
        row = json.loads((ROOT / (name + ".json")).read_text())
        if hashlib.sha256((ROOT / (name + ".bin")).read_bytes()).hexdigest() != row["ids_sha256"]:
            raise ValueError(f"Changed prompt IDs for {name}")
        yield name, row["prompt"], [], 640 if suite == "code" else 48
    elif suite == "human":
        for name, task in human().items():
            yield name, ("Implement this Python function. Return the complete Python code including "
                         "the signature and imports, without explanation.\n\n" + task["prompt"]), [], 768
    else:
        for name, task in bfcl().items():
            fn, = task["function"]
            msg, = task["question"][0]
            tool = dict(fn, parameters=schema(fn["parameters"]))
            yield name, msg["content"], [{"type": "function", "function": tool}], 192


def requests(args):
    rows = cases(args.suite, args.depth, args.variant)
    for name, text, tools, limit in islice(rows, args.start, args.start + args.count):
        body = dict(model="Swift", messages=[dict(role="user", content=text)], temperature=0,
                    seed=13, reasoning_effort="off", max_tokens=limit, stream=True,
                    stream_options=dict(include_usage=True))
        if tools:
            body["tools"] = tools
        if getattr(args, "response_prefix", ""):
            body["response_prefix"] = args.response_prefix
        yield name, body


def request(port, body):
    client = http.client.HTTPConnection(HOST, port, timeout=900)
    chunks, calls, times = [], {}, []
    start = time.monotonic()
    usage = finish = None
    done = False
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(body),
                       {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status, response.read(500))
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    raise ValueError("Unexpected reasoning tokens in a no-thinking run")
                finish = choice.get("finish_reason") or finish
                if delta.get("content") or delta.get("tool_calls"):
                    times.append(time.monotonic() - start)
                if delta.get("content"):
                    chunks.append(delta["content"])
                for part in delta.get("tool_calls", []):
                    call = calls.setdefault(part["index"], {"name": "", "arguments": ""})
                    for key in call:
                        call[key] += part.get("function", {}).get(key) or ""
        elapsed = time.monotonic() - start
    finally:
        client.close()
    if not done or not finish or not usage:
        raise ValueError("Incomplete response")
    count = usage["completion_tokens"]
    rate = None
    if len(times) > 1 and not calls and count > 1:
        rate = (count - 1) / (elapsed - times[0])
    return dict(usage=usage, finish=finish, content="".join(chunks), calls=list(calls.values()),
                ttft=times[0] if times else None, seconds=elapsed, client_tps=rate)


def command(args, port):
    address = ["--host", HOST, "--port", str(port)]
    ctx = str(args.depth + 1024 if args.suite in ("code", "retrieval") else 4096)
    binary = getattr(args, "rdna_bin", None)
    if binary and (args.engine != "rdna" or Path(binary).name != "rdna-infer"):
        raise ValueError("--rdna-bin requires a native rdna-infer executable")
    if args.engine == "rdna":
        return [binary or "./build/rdna-infer", "serve", "runs/phase1b", *address, "--ctx", ctx,
                *(["--chunk", str(args.chunk)] if args.chunk is not None else []),
                "--prefix-cache-mb", "0", "--vram-reserve-mb", "2200",
                *(["--stable-prefill"] if args.stable_prefill else []),
                *(["--validate"] if args.validate else [])]
    if args.stable_prefill:
        raise ValueError("--stable-prefill requires the native engine")
    weights = next((MODEL / "iq3").glob("Swift-*-IQ3_XXS-00001-of-00002.gguf"), None)
    ple = next((MODEL / "ngram").glob("*-Q8_0.gguf_file"), None)
    if not weights or not ple:
        raise ValueError("Set RDNA_REFERENCE_MODELS to the directory containing iq3/ and ngram/ fixtures")
    return [str(ROOT / "b13358/llama-server"), "-m", str(weights), "--ple", str(ple), *address,
            "--alias", "Swift", "-c", ctx, "-dev", "Vulkan0", "-ngl", "99", "-fit", "off",
            "-lzm", "on", "-np", "1", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
            "-ncmoe", str(args.cpu_layers), "--moe-cache-mib", str(args.cache),
            "-b", str(args.batch), "-ub", str(args.batch), "-t", str(args.threads),
            "-tb", str(args.threads), "--poll", "0", "--offline", "--no-webui", "--no-mmproj",
            "--jinja", "--no-context-shift", "--no-warmup", "--no-cache-prompt", "-cram", "0"]


def check_ids(port, body, name):
    def post(endpoint, data):
        conn = http.client.HTTPConnection(HOST, port, timeout=30)
        try:
            conn.request("POST", endpoint, json.dumps(data), {"Content-Type": "application/json"})
            return json.load(conn.getresponse())
        finally:
            conn.close()
    rendered = post("/apply-template", dict(body, chat_template_kwargs={"reasoning_effort": "off"}))
    ids = post("/tokenize", dict(content=rendered["prompt"], add_special=False, parse_special=True))
    raw = b"".join(i.to_bytes(4, "little") for i in ids["tokens"])
    if raw != (ROOT / (name + ".bin")).read_bytes():
        raise ValueError(f"Upstream token mismatch ({len(raw)//4} tokens)")


def preflight():
    cards = list(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used"))
    if len(cards) != 1:
        raise RuntimeError("Benchmark telemetry requires one AMD GPU with VRAM counters")
    gpu = cards[0].parent
    labels = {p.read_text().strip(): p.with_name(p.name.replace("_label", "_input"))
              for p in Path("/sys/class/hwmon").glob("hwmon*/temp*_label")}
    ram = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    cpu, junction = (int(labels[name].read_text()) for name in ("Tctl", "junction"))
    used = int((gpu / "mem_info_vram_used").read_text()) / 2**20
    print(f"Preflight CPU {cpu/1000} C, junction {junction/1000} C, VRAM {used:.0f} MiB, RAM available {ram/2**20:.1f} GiB")
    if not (0 < cpu < 70000 and 0 < junction < 65000 and used <= 2100 and ram >= 20 * 2**20):
        raise RuntimeError("Preflight failed, check load and memory")
    return {name: (gpu / name).read_text() for name in
            ("pp_dpm_mclk", "pp_power_profile_mode", "power_dpm_force_performance_level")}


def run(args):
    if args.response_prefix and (args.engine != "rdna" or args.suite not in ("code", "retrieval")):
        raise ValueError("Response prefixes are only for native retrieval diagnostics")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.label):
        raise ValueError("Choose a fresh run label")
    size = {"code": 1, "retrieval": 1, "human": 164, "tools": 400}[args.suite]
    if args.start < 0 or args.count < 1 or args.start + args.count > size:
        raise ValueError("Invalid case range")
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    config = preflight()
    directory = ROOT / args.label
    directory.mkdir()
    cmd = ["./scripts/safe_gpu_run.sh", "--timeout", str(args.timeout), "--max-junction", "95",
           "--cooldown", "6", "--", *command(args, port)]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_", "VK_", "RADV_"))}
    if "VK_DRIVER_FILES" in os.environ:
        env["VK_DRIVER_FILES"] = os.environ["VK_DRIVER_FILES"]
    if args.validate:
        env["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
    env["SAFE_GPU_RUN_MARGIN_C"] = "5"
    config["SAFE_GPU_RUN_MARGIN_C"] = env["SAFE_GPU_RUN_MARGIN_C"]
    if "RDNA_LOAD_MIB_S" in env:
        config["RDNA_LOAD_MIB_S"] = env["RDNA_LOAD_MIB_S"]
    config.update(command=cmd, args=vars(args), vulkan={k: v for k, v in env.items() if k.startswith("VK_")})
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    with (directory / "server.log").open("w") as log, (directory / "results.jsonl").open("w") as results:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            while proc.poll() is None:
                try:
                    c = http.client.HTTPConnection(HOST, port, timeout=2)
                    c.request("GET", "/health")
                    if c.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    c.close()
                time.sleep(.25)
            else:
                raise RuntimeError("Server startup failed, inspect server.log")
            for name, body in requests(args):
                if args.engine == "llama" and args.suite in ("code", "retrieval"):
                    check_ids(port, body, name)
                row = request(port, body)
                row.update(name=name, request_sha256=hashlib.sha256(json.dumps(body).encode()).hexdigest())
                print(json.dumps(row), file=results, flush=True)
                print(name, row["usage"], row["finish"], row["ttft"], row["client_tps"], flush=True)
                if args.suite in ("code", "retrieval"):
                    if row["usage"]["prompt_tokens"] != args.depth:
                        raise ValueError("Unexpected chat template or tokenizer length")
                    if row["usage"]["prompt_tokens_details"]["cached_tokens"]:
                        raise ValueError("Unexpected prompt reuse")
        finally:
            if proc.poll() is None:
                # Signal the server, leaving the guard active through shutdown and cooldown.
                children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children").read_text().split()
                for child in children:
                    try:
                        if Path(f"/proc/{child}/exe").resolve().name in ("rdna-infer", "llama-server"):
                            os.kill(int(child), signal.SIGINT)
                    except ProcessLookupError:
                        pass
            try:
                rc = proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait()
                raise
    log = (directory / "server.log").read_text(errors="replace")
    if rc or "[safe_gpu_run] rc=0 " not in log or re.search(r"Validation Error|VUID-|val_errors=[1-9]", log):
        raise RuntimeError("Invalid run, inspect server.log")
    if args.validate and args.engine == "rdna" and "val_errors=0" not in log:
        raise RuntimeError("Missing validation summary")
    (directory / "complete").touch()


def test_code(task, answer):
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", answer, re.S | re.I)
    code = match[1] if match else answer
    marker = os.urandom(16).hex()
    script = f"{code}\n{task['test']}\ncheck({task['entry_point']})\nprint('{marker}')\n"
    # No host home, project files, network or GPU inside the grading process.
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
           "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib", "/lib64",
           "--dev", "/dev", "--size", "16777216", "--tmpfs", "/tmp", "--chdir", "/tmp",
           "/usr/bin/prlimit", "--cpu=3", "--as=268435456", "--nproc=1", "--fsize=1048576",
           "--core=0", "--", "/usr/bin/python3", "-IS", "-"]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as p:
            p.stdin.write(script.encode())
            p.stdin.close()
            try:
                status = p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                return False
            return status == 0 and p.stdout.read(4096).strip().endswith(marker.encode())
    except BrokenPipeError:
        return False


def unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate argument")
    return obj


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    return a == b


def test_call(answers, row):
    if len(row["calls"]) != 1 or row["finish"] != "tool_calls":
        return False
    call = row["calls"][0]
    target, = answers[row["name"]]["ground_truth"]
    expected = target.get(call["name"])
    try:
        params = json.loads(call["arguments"], object_pairs_hook=unique_fields)
    except ValueError:
        return False
    if expected is None or not isinstance(params, dict) or params.keys() - expected.keys():
        return False
    # An empty string in the possible answers permits omitting an argument.
    return all(("" in values if key not in params else
                any(v != "" and typed_equal(params[key], v) for v in values))
               for key, values in expected.items())


def check_keys(content, keys, *, whole=False):
    try:
        answer = json.loads(content if whole else content.partition("\n")[0])
    except json.JSONDecodeError:
        return False
    return answer == keys and all(type(value) is int for value in answer)


def evaluate(label, *, unassisted=False):
    directory = ROOT / label
    if not (directory / "complete").is_file():
        raise ValueError("Incomplete or failed run")
    args = argparse.Namespace(**json.loads((directory / "config.json").read_text())["args"])
    if unassisted and getattr(args, "response_prefix", ""):
        raise ValueError("Cannot compare assisted results")
    suite = args.suite
    if suite == "human":
        tasks = human()
        first = tasks["HumanEval/0"]
        if not test_code(first, first["prompt"] + first["canonical_solution"]):
            raise RuntimeError("Sandbox positive control failed")
    if suite == "tools":
        answers = bfcl("possible_answer_")
    scores, rows = {}, {}
    lines = (directory / "results.jsonl").read_text().splitlines()
    for (name, body), row in zip(requests(args), map(json.loads, lines), strict=True):
        digest = hashlib.sha256(json.dumps(body).encode()).hexdigest()
        if row["name"] != name or row["request_sha256"] != digest:
            raise ValueError(f"{label}: unexpected request for {name}")
        rows[name] = row
        if suite == "human":
            passed = row["finish"] == "stop" and test_code(tasks[name], row["content"])
        elif suite == "tools":
            passed = test_call(answers, row)
        else:
            keys = json.loads((ROOT / (name + ".json")).read_text())["keys"]
            # The review grade only covers its first line, even at the generation cap.
            passed = (suite == "code" or row["finish"] == "stop") and check_keys(
                row["content"], keys, whole=suite == "retrieval")
        scores[name] = passed
    if not scores or len(scores) != args.count:
        raise ValueError("Missing or repeated cases")
    return args, rows, scores


def score(label):
    args, _, scores = evaluate(label)
    (ROOT / label / "scores.json").write_text(json.dumps(scores, indent=2))
    print(label, sum(scores.values()), "/", len(scores),
          "prefixed" if getattr(args, "response_prefix", "") else "unassisted")


def compare(baseline, candidate):
    def summary(rows, scores):
        seconds = sum(r["seconds"] for r in rows.values())
        rates = [r["client_tps"] for r in rows.values() if r["client_tps"] is not None]
        delays = [r["ttft"] for r in rows.values() if r["ttft"] is not None]
        # Structured call events can arrive all at once. Text-only failures
        # would otherwise supply every rate sample for a tool workload.
        return dict(passed=sum(scores.values()), seconds=seconds,
                    correct_per_minute=60 * sum(scores.values()) / seconds,
                    output_tokens=sum(r["usage"]["completion_tokens"] for r in rows.values()),
                    median_ttft=median(delays) if delays and before.suite != "tools" else None,
                    median_client_tps=median(rates) if rates and before.suite != "tools" else None)

    before, left, old = evaluate(baseline, unassisted=True)
    after, right, new = evaluate(candidate, unassisted=True)
    if before.validate != after.validate or list(left) != list(right):
        raise ValueError("Different validation settings or case sequence")
    for name, row in left.items():
        other = right[name]
        if (row["request_sha256"] != other["request_sha256"] or
                row["usage"]["prompt_tokens"] != other["usage"]["prompt_tokens"] or
                any(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in (row, other))):
            raise ValueError(f"Unmatched request or prompt reuse for {name}")
    return dict(cases=len(old), validation=before.validate,
                baseline=dict(label=baseline, **summary(left, old)),
                candidate=dict(label=candidate, **summary(right, new)),
                regressions=[k for k in old if old[k] and not new[k]],
                improvements=[k for k in old if not old[k] and new[k]],
                shared_failures=[k for k in old if not old[k] and not new[k]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--retrieval", action="store_true")
    prep.add_argument("--held-out", action="store_true", help="prepare independent variants 3–5")
    prep.add_argument("--depth", type=int, nargs="+", choices=DEPTHS, default=DEPTHS)
    sub.add_parser("score").add_argument("label")
    pair = sub.add_parser("compare", help="rescore matched unassisted requests")
    pair.add_argument("baseline")
    pair.add_argument("candidate")
    bench = sub.add_parser("run")
    bench.add_argument("label")
    bench.add_argument("engine", choices=["rdna", "llama"])
    bench.add_argument("suite", choices=["code", "retrieval", "human", "tools"])
    bench.add_argument("--depth", type=int, choices=DEPTHS, default=4096)
    bench.add_argument("--variant", type=int, choices=range(6), default=0)
    bench.add_argument("--start", type=int, default=0)
    bench.add_argument("--count", type=int, default=1)
    bench.add_argument("--cpu-layers", type=int, default=12)
    bench.add_argument("--cache", type=int, default=0)
    bench.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    bench.add_argument("--batch", type=int, choices=[256, 512, 1024], default=512)
    bench.add_argument("--chunk", type=int, choices=[64, 128, 256, 384, 448, 512])
    bench.add_argument("--timeout", type=int, default=300)
    bench.add_argument("--validate", action="store_true")
    bench.add_argument("--rdna-bin", help="native executable, uses its compiled-in shader directory")
    bench.add_argument("--stable-prefill", action="store_true")
    bench.add_argument("--response-prefix", default="")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.retrieval, args.held_out, args.depth)
    elif args.action == "score":
        score(args.label)
    elif args.action == "compare":
        print(json.dumps(compare(args.baseline, args.candidate), indent=2))
    else:
        run(args)
