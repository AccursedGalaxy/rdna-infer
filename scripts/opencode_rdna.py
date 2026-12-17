#!/usr/bin/env python3
"""Launch OpenCode against a guarded local rdna-infer server with large context."""

import argparse
from contextlib import contextmanager
import fcntl
import http.client
import json
import os
import select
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


def build_config(port: int, ctx: int, max_out: int, effort: str, model_label: str = "Swift 35B") -> dict:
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
                "models": {
                    "Swift": {
                        "name": model_label,
                        "tool_call": True,
                        "limit": {"context": ctx, "output": max_out},
                        "interleaved": {"field": "reasoning_content"},
                        "options": {"reasoningEffort": effort},
                    }
                },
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


def model_label_for(model_dir: str) -> str:
    name = Path(model_dir).name.lower()
    if "iq4" in name:
        return "Swift 35B IQ4"
    if "phase1b" in name or "iq3" in name:
        return "Swift 35B IQ3"
    return Path(model_dir).name or "Swift 35B"


def default_model_dir() -> str:
    iq4 = ROOT / "runs/models/swift-iq4-xs"
    if (iq4 / "manifest.json").is_file():
        return str(iq4)
    return str(ROOT / "runs/phase1b")


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Start OpenCode backed by a guarded local rdna-infer server."
    )
    grp = p.add_mutually_exclusive_group()
    grp.add_argument("--deep", action="store_const", const="deep", dest="preset", help="262K ctx / 64K output (default)")
    grp.add_argument("--fast", action="store_const", const="fast", dest="preset", help="128K ctx / 16K output")
    p.set_defaults(preset="deep")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--daemon", action="store_true", default=True, help="Keep the guarded server warm between OpenCode sessions (default)")
    mode.add_argument("--no-daemon", action="store_false", dest="daemon", help="Stop the server and release VRAM immediately when OpenCode exits")
    mode.add_argument("--stop-daemon", action="store_true", help="Stop the warm server and release VRAM immediately")
    mode.add_argument("--status", action="store_true", help="Show whether the warm server is running and where its log is")
    p.add_argument("--idle-timeout", type=int, help="Unload after N seconds without clients (default 900 = 15 min, 0 disables)")
    p.add_argument("--effort", choices=EFFORTS, default="low", help="Reasoning effort (default: low; use high for hard math/algos)")
    p.add_argument("--model-dir", default=default_model_dir(), help="Packed rdna-infer model bundle directory")
    p.add_argument("--binary", default=str(ROOT / "build/rdna-infer"), help="Path to rdna-infer binary")
    p.add_argument("--chunk", type=int, default=512, help="Prefill chunk size (default: 512)")
    p.add_argument("--vram-reserve-mb", type=int, default=2500, help="Free VRAM reserve in MiB (default: 2500)")
    p.add_argument("--temp", type=float, default=1.0, help="Default sampling temperature (default: 1.0)")
    p.add_argument("--timeout", type=int, default=14400, help="Guard timeout in seconds (default: 14400 = 4h)")
    p.add_argument("--max-junction", type=int, default=105, help="GPU junction limit in C (default: 105)")
    p.add_argument("--dry-run", action="store_true", help="Print launch plan and OpenCode config without starting")
    p.add_argument("opencode_args", nargs=argparse.REMAINDER, help="Extra arguments passed to opencode (prefix with --)")
    args = p.parse_args(argv)
    if args.stop_daemon or args.status:
        args.daemon = False
    if args.idle_timeout is not None and (not args.daemon or args.idle_timeout < 0):
        p.error("--idle-timeout requires daemon mode and a nonnegative number of seconds")
    if args.timeout <= 0:
        p.error("--timeout must be positive")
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


def server_plan(args):
    ctx, _ = PRESETS[args.preset]
    server_cmd = [
        str(ROOT / "scripts/safe_gpu_run.sh"),
        "--timeout", str(args.timeout),
        "--max-junction", str(args.max_junction),
        "--cooldown", "6",
        "--",
        str(Path(args.binary).resolve()),
        "serve",
        str(Path(args.model_dir).resolve()),
        "--host", "127.0.0.1",
        "--ctx", str(ctx),
        "--vram-reserve-mb", str(args.vram_reserve_mb),
        "--chunk", str(args.chunk),
        "--temp", str(args.temp),
        "--reasoning-effort", "low",
    ]
    server_env = os.environ.copy()
    server_env["VK_DRIVER_FILES"] = "/usr/share/vulkan/icd.d/radeon_icd.json"
    server_env.pop("VK_INSTANCE_LAYERS", None)
    if args.max_junction == 105:
        server_env["SAFE_GPU_RUN_PROFILE"] = "terminal-bench"
        server_env["SAFE_GPU_RUN_MARGIN_C"] = "5"
        server_env["SAFE_GPU_RUN_COMPUTE"] = "1"

    return server_cmd, server_env


@contextmanager
def guarded_server(command, env, log=None):
    port = free_port()
    proc = sp.Popen([*command, "--port", str(port)], env=env, stdin=sp.DEVNULL,
                    stdout=sp.DEVNULL, stderr=log, start_new_session=True)
    try:
        health = wait_ready(proc, port)
        yield proc, port, health
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except sp.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)


def daemon_loop(listener, command, env, idle):
    # Each launcher holds its socket open for the lifetime of its OpenCode process.
    clients = set()
    stop = None
    sock_path = Path(listener.getsockname())
    reason = "server exited"
    try:
        with guarded_server(command, env) as (proc, port, _):
            info = json.dumps(dict(command=command, port=port, idle=idle, pid=proc.pid)).encode()
            last = time.monotonic()
            while proc.poll() is None:
                ready, _, _ = select.select([listener, *clients], [], [], 0.25)
                for sock in ready:
                    if sock is listener:
                        conn, _ = listener.accept()
                        conn.settimeout(2)
                        try:
                            action = conn.recv(16)
                            if action == b"stop":
                                stop = conn
                                reason = "stopped by user"
                                break
                            if action == b"status":
                                state = json.dumps(dict(
                                    port=port, idle=idle, pid=proc.pid,
                                    clients=len(clients),
                                    idle_elapsed=0 if clients else round(time.monotonic() - last, 1),
                                )).encode()
                                conn.sendall(state)
                                conn.close()
                                continue
                            if action == b"attach":
                                conn.sendall(info)
                                clients.add(conn)
                                continue
                        except OSError:
                            pass
                        conn.close()
                    else:
                        clients.remove(sock)
                        sock.close()
                        last = time.monotonic()
                if stop:
                    break
                if idle and not clients and time.monotonic() - last >= idle:
                    reason = f"idle timeout ({idle}s)"
                    break
    finally:
        for sock in clients:
            sock.close()
        sock_path.unlink(missing_ok=True)
        listener.close()
        print(f"[opencode-rdna] daemon stopped ({reason}); VRAM released.", file=sys.stderr, flush=True)
        if stop:
            try:
                with stop:
                    stop.sendall(b"stopped")
            except OSError:
                pass


def runtime_dir():
    base = os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache"
    path = Path(base) / "opencode-rdna"
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077:
        raise RuntimeError(f"Expected a private runtime directory: {path}")
    return path


def connect_daemon(args, sock, command, env):
    directory = runtime_dir()
    address = str(directory / "control")
    log = directory / "server.log"
    # Serialize first launch and the readiness handshake across terminals.
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            sock.connect(address)
        except (FileNotFoundError, ConnectionRefusedError):
            if not args.daemon:
                return None
            Path(address).unlink(missing_ok=True)
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener, log.open("w") as out:
                listener.bind(address)
                listener.listen()
                idle = args.idle_timeout if args.idle_timeout is not None else 900
                fd = listener.fileno()
                sp.Popen([sys.executable, __file__, "--serve-daemon", str(fd), str(idle), *command[1:]],
                         pass_fds=(fd,), env=env, stdin=sp.DEVNULL, stdout=out, stderr=out, start_new_session=True)
                sock.connect(address)
        sock.settimeout(100)
        try:
            if args.stop_daemon:
                sock.sendall(b"stop")
                if sock.recv(32) != b"stopped":
                    raise RuntimeError(f"Daemon shutdown failed. See {log}")
                return True
            if args.status:
                sock.sendall(b"status")
                raw = sock.recv(65536)
                if not raw:
                    return None
                state = json.loads(raw)
                state["log"] = str(log)
                return state
            sock.sendall(b"attach")
            data = sock.recv(65536)
        except OSError as exc:
            raise RuntimeError(f"Daemon unavailable. See {log}") from exc
        if not data:
            raise RuntimeError(f"Daemon exited. See {log}")
        info = json.loads(data)
        if info["command"] != command or args.idle_timeout not in (None, info["idle"]):
            raise RuntimeError("Daemon settings differ. Use --stop-daemon before changing server options.")
        return info


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    ctx, max_out = PRESETS[args.preset]
    command, env = server_plan(args)
    label = model_label_for(args.model_dir)
    if args.stop_daemon:
        if not args.dry_run:
            with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
                stopped = connect_daemon(args, sock, command, env)
                print("Daemon stopped." if stopped else "No daemon running.")
        return 0
    if args.status:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
            state = connect_daemon(args, sock, command, env)
            if not state:
                print("No daemon running.")
            else:
                idle_str = "disabled" if not state["idle"] else f"{state['idle']}s (idle {state['idle_elapsed']}s)"
                print(f"Running on 127.0.0.1:{state['port']} (clients={state['clients']}, idle={idle_str}, log={state['log']})")
        return 0
    client_cmd = [find_opencode(), "--standalone", *args.opencode_args]

    if args.dry_run:
        print(json.dumps({
            "cwd": os.getcwd(),
            "preset": args.preset,
            "context": ctx,
            "output": max_out,
            "effort": args.effort,
            "daemon": args.daemon,
            "idle_timeout": (900 if args.idle_timeout is None else args.idle_timeout) if args.daemon else None,
            "server_cmd": [*command, "--port", "0"],
            "client_cmd": client_cmd,
            "config": build_config(0, ctx, max_out, args.effort, label),
        }, indent=2))
        return 0

    if not os.access(args.binary, os.X_OK):
        raise RuntimeError(f"Missing rdna-infer binary: {args.binary}")

    if args.daemon:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as sock:
            info = connect_daemon(args, sock, command, env)
            if info:
                log_path = runtime_dir() / "server.log"
                idle_note = "no auto-unload" if not info["idle"] else f"auto-unloads after {info['idle']}s idle"
                print(f"Warm server on 127.0.0.1:{info['port']} ({idle_note}; log: {log_path}).", file=sys.stderr)
                return run_client(client_cmd, build_config(info["port"], ctx, max_out, args.effort, label))

    start = time.monotonic()
    with tempfile.TemporaryFile(mode="w+") as log:
        print(f"Starting rdna-infer ({args.preset}, effort={args.effort}, one-shot)...", file=sys.stderr)
        try:
            with guarded_server(command, env, log) as (_, port, health):
                print(f"Ready in {time.monotonic() - start:.1f}s (free_vram={health.get('free_vram_mib')} MiB).",
                      file=sys.stderr)
                return run_client(client_cmd, build_config(port, ctx, max_out, args.effort, label))
        except Exception:
            log.seek(0)
            print(log.read()[-1200:], file=sys.stderr)
            raise


def run_client(client_cmd, config):
    with tempfile.TemporaryDirectory(prefix="rdna-opencode-") as tmp:
        cfg_path = Path(tmp) / "config.json"
        cfg_path.write_text(json.dumps(config, indent=2))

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

        app = sp.Popen(client_cmd, env=client_env)
        try:
            return app.wait()
        finally:
            if app.poll() is None:
                app.terminate()
                app.wait(timeout=5)


if __name__ == "__main__":
    try:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        if sys.argv[1:2] == ["--serve-daemon"]:
            with socket.socket(fileno=int(sys.argv[2])) as listener:
                daemon_loop(listener, [str(ROOT / "scripts/safe_gpu_run.sh"), *sys.argv[4:]],
                            os.environ, int(sys.argv[3]))
            sys.exit(0)
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
