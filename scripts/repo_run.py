"""Run one guarded repository task. Keep incomplete runs for diagnosis."""
import argparse
from contextlib import redirect_stdout
import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import struct
import subprocess
import sys
import time

import phase5
from repo_bench import BASE, DEPTHS, FORMATS, ROOT, SEARCH, TASKS, TOKENIZER, cohort, digest, edit, fixture, grade

ENGINES = ("rdna", "llama", "strata")
# Verify that the workload stays in the guard's process group across systemd-run.
LAUNCH = """
import os, sys
from pathlib import Path
group = Path('/proc/self/cgroup').read_text().strip().split('::')[1]
quota = Path('/sys/fs/cgroup'+group+'/cpu.max').read_text().strip()
if quota != '6000 10000' or os.getpid() != os.getpgrp() or os.getenv('SAFE_GPU_RUN_ACTIVE') != '1':
    sys.exit('Missing quota or guard')
print('cpu.max', quota, file=sys.stderr)
os.execv(sys.argv[1], sys.argv[1:])
"""


def inputs(name, depth, edit_format="lines"):
    path = fixture(name, depth, edit_format)
    meta = json.loads(path.with_suffix(".json").read_text())
    raw = path.with_suffix(".bin").read_bytes()
    if ((meta["name"], meta["depth"], meta["commit"]) != (name, depth, BASE)
            or meta.get("edit_format", "lines") != edit_format
            or len(raw) != depth * 4 or digest(raw) != meta["ids_sha256"]
            or digest(meta["prompt"].encode()) != meta["prompt_sha256"]):
        raise ValueError("Changed fixture")
    return meta, list(struct.unpack(f"<{depth}I", raw))


def request_body(meta, limit, search_prefix=False):
    body = dict(model="Swift", messages=[dict(role="user", content=meta["prompt"])],
                temperature=0, seed=13, reasoning_effort="off", max_tokens=limit,
                stream=True, stream_options=dict(include_usage=True))
    if search_prefix:
        if meta.get("edit_format") != "search":
            raise ValueError("Search prefix requires search prompts")
        body["response_prefix"] = SEARCH + "\n"
    return body


def command(engine, depth, limit, folder, port):
    if engine == "strata":
        p = phase5.ROOT
        ple = next((phase5.MODEL/"ngram").glob("*-Q8_0.gguf_file"))
        return [str(p/"q4/strata"), "--pack", str(p/"pack"), "--native", str(p/"trunk.gguf"),
                "--native-dense-gguf", str(p/"trunk.gguf"), "--ple-gguf", str(ple),
                "--tokens-file", str(folder/"prompt.ids"), "--max-context", str(depth+1024),
                "--max-new", str(limit), "--greedy", "--stop-eos", "--kv", "int8",
                "--prefill", "256", "--pool-workers", "1", "--expert-cache", "4096",
                "--expert-profile", str(p/"profile.bin"), "--vram-reserve-mib", "3072",
                "--spec", "2", "--suffix-draft", "0", "--pcie-frac", "1"]
    args = argparse.Namespace(engine=engine, suite="code", depth=depth, chunk=None,
                              stable_prefill=False, validate=True, batch=512, threads=4,
                              cpu_layers=6, cache=0,
                              rdna_bin="runs/phase5/overlap/rdna-infer" if engine == "rdna" else None)
    return phase5.command(args, port)


def decode_strata(text, expected, limit):
    def tokens(key):
        line, = re.findall("^"+key+r"  :(.*)$", text, re.M)
        return list(map(int, line.split()))
    output = tokens("output")
    if tokens("prompt") != expected or not 0 < len(output) <= limit:
        raise ValueError("Unmatched prompt or output size")
    if "share 256/256 of the misses" not in text:
        raise ValueError("Missing GPU expert placement")
    stop = output[-1] in (248044, 248046)
    if not stop and len(output) < limit:
        raise ValueError("Short Strata output")
    content = subprocess.check_output([ROOT/"repo_prompt", TOKENIZER, "--decode"],
                                      input=" ".join(map(str, output[:-1] if stop else output)).encode())
    ttft = float(re.search(r"time to first token ([\d.]+) ms", text)[1])/1000
    return dict(content=content.decode(errors="replace"), ttft=ttft, calls=[],
                finish="stop" if stop else "length", usage=dict(completion_tokens=len(output),
                prompt_tokens=len(expected), prompt_tokens_details=dict(cached_tokens=0)))


def serve(proc, engine, port, body, path):
    while proc.poll() is None:
        conn = http.client.HTTPConnection(phase5.HOST, port, timeout=2)
        try:
            conn.request("GET", "/health")
            if conn.getresponse().status == 200:
                break
        except OSError:
            pass
        finally:
            conn.close()
        time.sleep(.2)
    else:
        raise RuntimeError("Server startup failed")
    if engine == "llama":
        phase5.check_ids(port, body, str(path.resolve()))
    return phase5.request(port, body)


def close_server(proc, binary):
    children = Path(f"/proc/{proc.pid}/task/{proc.pid}/children")
    if proc.poll() is None and children.exists():
        for pid in children.read_text().split():
            try:
                if Path(f"/proc/{pid}/exe").resolve() == Path(binary).resolve():
                    os.kill(int(pid), signal.SIGINT)
            except ProcessLookupError:
                pass
    return proc.wait()


def metrics(log, engine):
    summary = re.search(r"\[safe_gpu_run\] rc=0 junction_peak=(\d+)C Tctl_peak=(\d+)mC "
                        r"vram_peak_bytes=(\d+) free_min_bytes=(\d+)", log)
    if (not summary or "cpu.max 6000 10000" not in log
            or re.search(r"Validation Error|VUID-|val_errors=[1-9]|non_finite=[1-9]|ABORTED|REFUSED", log)
            or (engine == "rdna" and "val_errors=0" not in log)):
        raise ValueError("Missing guard or validation failure")
    junction, cpu, peak, free = map(int, summary.groups())
    if not (0 < junction < 90 and 0 < cpu < 85000 and peak > 0 and free >= 2048 << 20):
        raise ValueError("Invalid thermal or memory readings")
    return dict(cpu_c=cpu/1000, junction_c=junction, peak_mib=peak/2**20, free_mib=free/2**20)


def score(name, row, edit_format="lines"):
    if row["calls"] or row["finish"] != "stop":
        return "incomplete"
    try:
        candidate = edit(TASKS[name], row["content"], edit_format)
    except ValueError:
        return "invalid-patch"
    return grade(name, candidate)


def run(args):
    name, engine, depth, limit = args.task, args.engine, args.depth, args.limit
    meta, ids = inputs(name, depth, args.edit_format)
    if args.search_prefix and engine != "rdna":
        raise ValueError("Search prefix requires the native server")
    body = request_body(meta, limit, args.search_prefix)
    folder = cohort(ROOT, args.edit_format)/args.label/str(depth)/name/engine
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    (folder/"prompt.ids").write_text(",".join(map(str, ids)))
    with socket.socket() as sock:
        sock.bind((phase5.HOST, 0))
        port = sock.getsockname()[1]
    binary = command(engine, depth, limit, folder, port)
    cmd = ["./scripts/safe_gpu_run.sh", "--timeout", "120" if depth == 4096 else "210",
           "--max-junction", "95", "--cooldown", "6", "--", "systemd-run", "--user", "--scope",
           "-p", "CPUQuota=60%", "-p", "CPUQuotaPeriodSec=10ms", "--",
           sys.executable, "-B", "-c", LAUNCH, *binary]
    env = {k: v for k, v in os.environ.items() if not k.startswith(
        ("GGML_", "LLAMA_", "RDNA_", "STRATA_", "VK_", "RADV_"))}
    settings = dict(SAFE_GPU_RUN_MARGIN_C="5", RDNA_LOAD_MIB_S="640")
    if engine == "strata":
        settings.update(STRATA_FETCH_THREADS="1", STRATA_STAGER_THREADS="1",
                        STRATA_IO_PF_THREADS="1", STRATA_IO_THREADS="1")
    else:
        settings["VK_INSTANCE_LAYERS"] = "VK_LAYER_KHRONOS_validation"
        if "VK_DRIVER_FILES" in os.environ:
            settings["VK_DRIVER_FILES"] = os.environ["VK_DRIVER_FILES"]
    # Keep the refused sample even when the caller captures or discards stdout.
    with (folder/"preflight").open("w") as out, redirect_stdout(out):
        profile = phase5.preflight()
    config = dict(args=vars(args), command=cmd, settings=settings,
                  ids_sha256=meta["ids_sha256"], request_sha256=digest(json.dumps(body).encode()),
                  commit=BASE, profile=profile)
    (folder/"config.json").write_text(json.dumps(config, indent=2))
    if subprocess.run(["fuser", "-v", "/dev/kfd"]).returncode != 1:
        raise RuntimeError("HIP device busy")
    with (folder/"preflight").open("a") as out:
        subprocess.run(["bash", "runs/thermal/resume.sh", "preflight"], stdout=out,
                       stderr=subprocess.STDOUT, check=True)
    with (folder/"log").open("w") as log, (folder/"stdout").open("w") as out:
        start = time.monotonic()
        proc = subprocess.Popen(cmd, stdout=out if engine == "strata" else log,
                                stderr=log, env=env | settings, start_new_session=True)
        try:
            if engine != "strata":
                row = serve(proc, engine, port, body, fixture(name, depth, args.edit_format))
        finally:
            rc = proc.wait() if engine == "strata" else close_server(proc, binary[0])
        elapsed = time.monotonic() - start
    if rc:
        raise RuntimeError(f"Guard exited {rc}, see {folder}/log")
    sensors = metrics((folder/"log").read_text(errors="replace"), engine)
    subprocess.run(["sh", "runs/thermal/kraken-pump.sh", "--check"], check=True)
    if engine == "strata":
        row = decode_strata((folder/"stdout").read_text(), ids, limit)
    usage = row["usage"]
    if (usage["prompt_tokens"] != depth or usage["prompt_tokens_details"]["cached_tokens"]
            or not 0 < usage["completion_tokens"] <= limit):
        raise ValueError("Mismatched token budget or prefix reuse")
    row.update(sensors, guarded_seconds=elapsed)
    (folder/"response.json").write_text(json.dumps(row, indent=2))
    result = score(name, row, args.edit_format)
    (folder/"grade").write_text(result+"\n")
    print(result, row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("engine", choices=ENGINES)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("depth", type=int, choices=DEPTHS)
    parser.add_argument("--limit", type=int, choices=(32, 128, 256, 512, 1024), default=256)
    parser.add_argument("--edit-format", choices=FORMATS, default="lines")
    parser.add_argument("--search-prefix", action="store_true", help="Supply the opening SEARCH marker (native only)")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.label):
        parser.error("Use a simple run label")
    run(args)
