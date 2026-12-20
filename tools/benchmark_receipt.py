"""Convert one completed, guarded 'rdna-infer run --stats' stderr log to JSON."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re


def turns_from_stats(log):
    turns = []
    for line in log.splitlines():
        if "prefill_tokens=" not in line:
            continue
        fields = dict(re.findall(r"(\w+)=(\S+)", line))
        turn = {key: int(fields[key]) for key in
                ("prefill_tokens", "cached_prefix_tokens", "decode_tokens")}
        for key in ("prefill_ms", "decode_ms", "prefill_tok_s", "decode_tok_s"):
            turn[key] = float(fields[key])
        if not all(math.isfinite(x) and x >= 0 for x in turn.values()):
            raise ValueError("Invalid timing or token count")
        turns.append(turn)
    if not turns:
        raise ValueError("No CLI --stats turns")
    return turns


def receipt(args):
    raw = args.log.read_bytes()
    log = raw.decode()
    guard = re.fullmatch(
        r"\[safe_gpu_run\] rc=0 junction_peak=(\d+)C Tctl_peak=(\d+)mC "
        r"vram_peak_bytes=(\d+) free_min_bytes=(\d+)", log.strip().split("\n")[-1])
    if not guard or log.count("[safe_gpu_run] rc=") != 1:
        raise ValueError("Expected one successful final guard summary")
    if re.search(r"(?:val_errors|non_finite)=[1-9]", log):
        raise ValueError("Failed validation or non-finite output")
    junction, tctl, peak, free = map(int, guard.groups())
    if not re.fullmatch("[0-9a-f]{40}", args.commit):
        raise ValueError("Supply the full commit SHA of the measured binary")
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd or Path(cmd[0]).name != "safe_gpu_run.sh":
        raise ValueError("Supply the guarded command after --")
    start = cmd.index("--") + 1
    if Path(cmd[start]).name != "rdna-infer" or cmd[start + 1] != "run" or "--stats" not in cmd:
        raise ValueError("Expected rdna-infer run with --stats")
    if any(arg.startswith("--api-key") or "/home/" in arg for arg in cmd):
        raise ValueError("Use portable paths and omit credentials")
    ctx = int(cmd[cmd.index("--ctx") + 1])
    if min(ctx, args.ram_gib, args.mclk_mhz, peak) <= 0 or free < 2048 * 2**20:
        raise ValueError("Invalid hardware, context or free VRAM below 2048 MiB")
    if any(not value.strip() for value in vars(args).values() if isinstance(value, str)):
        raise ValueError("Metadata must not be empty")
    return {
        "schema_version": 1,
        "workload": args.workload,
        "hardware": {
            "gpu": args.gpu, "vram_mib": round((peak + free) / 2**20),
            "mesa": args.mesa, "cpu": args.cpu, "ram_gib": args.ram_gib,
            "nvme": args.nvme, "mclk_mhz": args.mclk_mhz,
        },
        "runs": [{
            "engine": "rdna-infer", "commit_sha": args.commit,
            "command": cmd, "power_profile": args.power_profile,
            "model": args.model, "quant": args.quant, "context_tokens": ctx,
            "min_free_vram_mib": free / 2**20, "peak_vram_mib": peak / 2**20,
            "peak_junction_c": junction, "peak_cpu_c": tctl / 1000,
            "source_sha256": {"stderr": hashlib.sha256(raw).hexdigest()},
            "turns": turns_from_stats(log),
        }],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workload", "commit", "gpu", "mesa", "cpu", "nvme", "model", "quant"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--power-profile", required=True, choices=["auto", "COMPUTE"])
    parser.add_argument("--ram-gib", type=int, required=True)
    parser.add_argument("--mclk-mhz", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="Recorded argv, including the guard. Never executed.")
    args = parser.parse_args()
    try:
        print(json.dumps(receipt(args), indent=2, allow_nan=False))
    except (ValueError, KeyError, IndexError, OSError) as exc:
        parser.error(f"Cannot export receipt: {exc}")


if __name__ == "__main__":
    main()
