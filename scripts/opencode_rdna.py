#!/usr/bin/env python3
"""Launch OpenCode against a guarded local rdna-infer server with large context."""

import argparse
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess as sp
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "deep": (262144, 65536),
    "fast": (131072, 16384),
}
EFFORTS = ("off", "low", "high", "xhigh")
DEFAULT_PROMPT = (
    "Work in the current repository. Read only the files and lines you need. "
    "Use edit with a unique, exact oldString and a minimal newString. "
    "Preserve unrelated changes. Run the smallest relevant check. "
    "Report the result and any remaining problem briefly."
)


def find_opencode() -> str:
    env_bin = os.environ.get("OPENCODE_BIN")
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    mise_cli = (
        Path.home()
        / ".local/share/mise/installs/opencode/2.5.1/node_modules/@opencode/cli/bin/opencode.exe"
    )
    if os.access(mise_cli, os.X_OK):
        return str(mise_cli)
    found = shutil.which("opencode")
    if found:
        return found
    raise RuntimeError("OpenCode binary not found; set OPENCODE_BIN or install opencode")


def build_config(port: int, ctx: int, max_out: int, effort: str) -> dict:
    model = {
        "name": "Swift 35B IQ3",
        "tool_call": True,
        "limit": {"context": ctx, "output": max_out},
        "interleaved": {"field": "reasoning_content"},
        "options": {"reasoningEffort": effort},
    }
    return {
        "enabled_providers": ["local"],
        "provider": {
            "local": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "Local (rdna-infer)",
                "options": {
                    "baseURL": f"http://127.0.0.1:{port}/v1",
                    "apiKey": "local",
                },
                "models": {"Swift": model},
            }
        },
        "model": "local/Swift",
        "small_model": "local/Swift",
        "autoupdate": False,
        "share": "disabled",
        "automations": False,
        "lsp": True,
        "mcp": {},
        "agent": {
            "build": {"prompt": DEFAULT_PROMPT},
            "title": {"disable": True},
            "summary": {"disable": True},
        },
        "compaction": {
            "auto": True,
            "background": False,
            "buffer": "15%",
            "keep": {"tokens": 8192},
        },
        "tool_output": {"max_lines": 200, "max_bytes": 12000},
    }


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Start OpenCode backed by a guarded local rdna-infer server."
    )
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--deep", action="store_const", const="deep", dest="preset", help="262K ctx / 64K output (default)")
    grp.add_argument("--fast", action="store_const", const="fast", dest="preset", help="128K ctx / 16K output")
    p.set_defaults(preset="deep")
    p.add_argument("--effort", choices=EFFORTS, default="low", help="Reasoning effort (default: low; use high for hard math/algos)")
    p.add_argument("--model-dir", default=str(ROOT / "runs/phase1b"), help="Packed rdna-infer model bundle directory")
    p.add_argument("--binary", default=str(ROOT / "build/rdna-infer"), help="Path to rdna-infer binary")
    p.add_argument("--chunk", type=int, default=512, help="Prefill chunk size (default: 512)")
    p.add_argument("--vram-reserve-mb", type=int, default=2500, help="Free VRAM reserve in MiB (default: 2500)")
    p.add_argument("--temp", type=float, default=1.0, help="Default sampling temperature (default: 1.0)")
    p.add_argument("--timeout", type=int, default=14400, help="Guard timeout in seconds (default: 14400 = 4h)")
    p.add_argument("--max-junction", type=int, default=105, help="GPU junction limit in C (default: 105)")
    p.add_argument("--dry-run", action="store_true", help="Print launch plan and OpenCode config without starting")
    p.add_argument("opencode_args", nargs=argparse.REMAINDER, help="Extra arguments passed to opencode (prefix with --)")
    args = p.parse_args(argv)
    if args.opencode_args and args.opencode_args[0] == "--":
        args.opencode_args = args.opencode_args[1:]
    return args


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_ready(proc: sp.Popen, port: int, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"rdna-infer exited early with code {proc.returncode}")
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            c.request("GET", "/health")
            res = c.getresponse()
            if res.status == 200:
                data = json.load(res)
                if data.get("status") == "ok":
                    return data
        except OSError:
            pass
        finally:
            c.close()
        time.sleep(0.25)
    raise TimeoutError("rdna-infer health check timed out")


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    ctx, max_out = PRESETS[args.preset]
    port = 0 if args.dry_run else free_port()
    cli = find_opencode()
    cfg = build_config(port, ctx, max_out, args.effort)

    server_cmd = [
        str(ROOT / "scripts/safe_gpu_run.sh"),
        "--timeout", str(args.timeout),
        "--max-junction", str(args.max_junction),
        "--cooldown", "6",
        "--",
        args.binary,
        "serve",
        args.model_dir,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--ctx", str(ctx),
        "--vram-reserve-mb", str(args.vram_reserve_mb),
        "--chunk", str(args.chunk),
        "--temp", str(args.temp),
        "--reasoning-effort", args.effort,
    ]
    server_env = os.environ.copy()
    server_env["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    server_env.pop("VK_INSTANCE_LAYERS", None)
    if args.max_junction == 105:
        server_env["SAFE_GPU_RUN_PROFILE"] = "terminal-bench"
        server_env["SAFE_GPU_RUN_MARGIN_C"] = "5"
        server_env["SAFE_GPU_RUN_COMPUTE"] = "1"

    client_cmd = [cli, "--standalone", *args.opencode_args]

    if args.dry_run:
        print(json.dumps({
            "cwd": os.getcwd(),
            "preset": args.preset,
            "context": ctx,
            "output": max_out,
            "effort": args.effort,
            "server_cmd": server_cmd,
            "client_cmd": client_cmd,
            "config": cfg,
        }, indent=2))
        return 0

    if not os.access(args.binary, os.X_OK):
        raise RuntimeError(f"Missing rdna-infer binary: {args.binary}")

    with tempfile.TemporaryDirectory(prefix="rdna-opencode-") as tmp:
        tmp_path = Path(tmp)
        cfg_path = tmp_path / "config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2))
        log_path = tmp_path / "server.log"

        client_env = {k: v for k, v in os.environ.items() if not k.startswith("OPENCODE_")}
        client_env.update({
            "OPENCODE_CONFIG": str(cfg_path),
            "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
            "OPENCODE_DISABLE_MODELS_FETCH": "1",
            "OPENCODE_DISABLE_FREE_MODELS": "1",
            "OPENCODE_DISABLE_AUTOUPDATE": "1",
            "NO_PROXY": "127.0.0.1,localhost," + client_env.get("NO_PROXY", ""),
            "no_proxy": "127.0.0.1,localhost," + client_env.get("no_proxy", ""),
        })

        print(
            f"Starting rdna-infer ({args.preset}: {ctx} ctx / {max_out} out, effort={args.effort}, temp={args.temp}) on 127.0.0.1:{port}...",
            file=sys.stderr,
            flush=True,
        )
        t0 = time.monotonic()
        with log_path.open("w") as log_f:
            srv = sp.Popen(server_cmd, env=server_env, stdin=sp.DEVNULL, stdout=sp.DEVNULL, stderr=log_f, start_new_session=True)
            try:
                health = wait_ready(srv, port)
                print(
                    f"Ready in {time.monotonic() - t0:.1f}s (free_vram={health.get('free_vram_mib')} MiB).",
                    file=sys.stderr,
                    flush=True,
                )
                app = sp.Popen(client_cmd, env=client_env)
                try:
                    return app.wait()
                finally:
                    if app.poll() is None:
                        app.terminate()
                        app.wait(timeout=5)
            except Exception:
                log_f.flush()
                tail = log_path.read_text(errors="replace")[-1200:]
                if tail:
                    print(tail, file=sys.stderr)
                raise
            finally:
                if srv.poll() is None:
                    os.killpg(srv.pid, signal.SIGTERM)
                    try:
                        srv.wait(timeout=15)
                    except sp.TimeoutExpired:
                        os.killpg(srv.pid, signal.SIGKILL)
                        srv.wait()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
