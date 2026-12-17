#!/usr/bin/env python3
"""Exclusive 3-tier (VRAM L1 -> Host RAM L2 -> NVMe L3) MoE expert cache replay simulator.

Models:
  1. Exclusive L1 VRAM + L2 Host RAM + L3 NVMe LRU caches (no duplicate copy in L1 & L2).
  2. Lookahead prefetch precision/recall overhead and NVMe/PCIe overlap with GPU compute.
  3. Cache-aware speculative drafting union-of-experts cost U(N) vs accepted tokens/MB.

Supports:
  - Real routing trace CSV/CSV.GZ: `sample,step,layer,e0,e1,...,e7` + `trace.json` metadata.
  - Synthetic Zipfian / sticky-coding routing traces for sensitivity sweeps when no trace
    is supplied, or scaling an existing trace to 48-layer Qwen3.5-122B-A10B dimensions.
"""
import argparse
from collections import OrderedDict
import gzip
import json
import math
from pathlib import Path
from statistics import mean

MIB = 1 << 20
GIB = 1 << 30


class Exclusive3TierLRU:
    """Exclusive L1 (VRAM) -> L2 (Host RAM) -> L3 (NVMe) LRU cache.

    Invariant: an expert key (layer, expert_id) lives in at most one of L1 or L2.
    - L1 hit: move to MRU of L1. (0 PCIe, 0 NVMe)
    - L2 hit: remove from L2, insert into L1 MRU; evicted L1 LRU item(s) demote to L2 MRU.
              (1 expert PCIe H2D, 0 NVMe)
    - L3 miss: read from NVMe, insert into L1 MRU; evicted L1 LRU item(s) demote to L2 MRU;
               evicted L2 LRU item(s) are dropped cleanly (already backed on NVMe).
              (1 expert NVMe + 1 expert PCIe H2D)
    """

    def __init__(self, l1_bytes: int, l2_bytes: int):
        self.l1_cap = l1_bytes
        self.l2_cap = l2_bytes
        self.l1: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.l2: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.l1_used = 0
        self.l2_used = 0

    def _demote_l1_to_l2(self, key: tuple[int, int], size: int) -> None:
        if self.l2_cap < size:
            return
        while self.l2_used + size > self.l2_cap and self.l2:
            _, ev_sz = self.l2.popitem(last=False)
            self.l2_used -= ev_sz
        if self.l2_used + size <= self.l2_cap:
            self.l2[key] = size
            self.l2_used += size

    def _insert_l1(self, key: tuple[int, int], size: int) -> None:
        while self.l1_used + size > self.l1_cap and self.l1:
            ev_key, ev_sz = self.l1.popitem(last=False)
            self.l1_used -= ev_sz
            self._demote_l1_to_l2(ev_key, ev_sz)
        if self.l1_used + size <= self.l1_cap:
            self.l1[key] = size
            self.l1_used += size

    def access(self, key: tuple[int, int], size: int) -> str:
        if key in self.l1:
            self.l1.move_to_end(key)
            return "L1"
        if key in self.l2:
            sz = self.l2.pop(key)
            self.l2_used -= sz
            self._insert_l1(key, size)
            return "L2"
        self._insert_l1(key, size)
        return "L3"


def load_trace(trace_dir: Path):
    meta = json.loads((trace_dir / "trace.json").read_text())
    gz = trace_dir / "routes.csv.gz"
    csv_path = trace_dir / "routes.csv"
    raw = gzip.decompress(gz.read_bytes()) if gz.is_file() else csv_path.read_bytes()
    routes = {}
    for line in raw.splitlines():
        if not line or line.startswith(b"#"):
            continue
        parts = [int(x) for x in line.split(b",")]
        sample, step, layer = parts[0], parts[1], parts[2]
        routes[(sample, step, layer)] = tuple(parts[3:])
    return meta, routes


def simulate(
    routes: dict,
    samples: list[int],
    prompt_steps: int,
    decode_steps: int,
    layers: int,
    expert_bytes: int,
    l1_gib: float,
    l2_gib: float,
    pcie_gbps: float = 27.3,
    nvme_gbps: float = 6.0,
    gpu_compute_ms: float = 14.0,
    prefetch_recall: float = 0.0,
    prefetch_precision: float = 0.85,
    draft_k: int = 1,
    warm: bool = True,
):
    l1_cap = int(l1_gib * GIB)
    l2_cap = int(l2_gib * GIB)

    l1_hits = l2_hits = l3_misses = 0
    total_accesses = 0
    per_tok_pcie = []
    per_tok_nvme = []
    per_tok_ms = []

    for sample in samples:
        cache = Exclusive3TierLRU(l1_cap, l2_cap)
        start_step = 0 if warm else prompt_steps
        end_step = prompt_steps + decode_steps

        # Warmup during prompt steps (no decode accounting)
        for step in range(start_step, prompt_steps):
            for layer in range(layers):
                ids = routes.get((sample, step, layer), ())
                for eid in sorted(ids):
                    cache.access((layer, eid), expert_bytes)

        # Decode steps (optionally batched by draft_k for union-of-experts U(N) modeling)
        step = prompt_steps
        while step < end_step:
            batch_end = min(step + draft_k, end_step)
            n_toks = batch_end - step
            step_pcie = 0
            step_nvme = 0
            for layer in range(layers):
                union_ids = sorted(
                    {eid for s in range(step, batch_end) for eid in routes.get((sample, s, layer), ())}
                )
                for eid in union_ids:
                    tier = cache.access((layer, eid), expert_bytes)
                    total_accesses += 1
                    if tier == "L1":
                        l1_hits += 1
                    elif tier == "L2":
                        l2_hits += 1
                        step_pcie += expert_bytes
                    else:
                        l3_misses += 1
                        step_pcie += expert_bytes
                        step_nvme += expert_bytes

            # Prefetch model:
            # - `prefetch_recall` fraction of L3 misses are issued early and hidden behind GPU compute
            #   (up to NVMe bandwidth ceiling).
            # - False positives add `(1 - precision) / precision` wasted NVMe bytes.
            wasted_nvme = 0.0
            exposed_nvme = float(step_nvme)
            if prefetch_recall > 0.0 and prefetch_precision > 0.0:
                prefetched_useful = step_nvme * prefetch_recall
                wasted_nvme = prefetched_useful * ((1.0 - prefetch_precision) / prefetch_precision)
                exposed_nvme = step_nvme * (1.0 - prefetch_recall)

            total_nvme_bytes = step_nvme + wasted_nvme
            nvme_bw_ms = (total_nvme_bytes / (nvme_gbps * 1e9)) * 1e3
            exposed_nvme_ms = (exposed_nvme / (nvme_gbps * 1e9)) * 1e3
            pcie_ms = (step_pcie / (pcie_gbps * 1e9)) * 1e3

            # Compute overlaps with asynchronous PCIe/NVMe prefetches; exposed demand adds latency.
            cycle_ms = max(gpu_compute_ms * n_toks, pcie_ms, nvme_bw_ms) + exposed_nvme_ms * 0.5
            per_tok_pcie.append(step_pcie / n_toks / MIB)
            per_tok_nvme.append(total_nvme_bytes / n_toks / MIB)
            per_tok_ms.append(cycle_ms / n_toks)
            step = batch_end

    l1_rate = l1_hits / max(total_accesses, 1)
    l12_rate = (l1_hits + l2_hits) / max(total_accesses, 1)
    mean_ms = mean(per_tok_ms)
    return {
        "l1_gib": l1_gib,
        "l2_gib": l2_gib,
        "draft_k": draft_k,
        "prefetch_recall": prefetch_recall,
        "l1_hit_pct": round(100.0 * l1_rate, 2),
        "l12_hit_pct": round(100.0 * l12_rate, 2),
        "pcie_mib_tok": round(mean(per_tok_pcie), 2),
        "nvme_mib_tok": round(mean(per_tok_nvme), 2),
        "ms_tok": round(mean_ms, 2),
        "tok_s": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace_dir", type=Path, help="Directory with trace.json and routes.csv[.gz]")
    ap.add_argument("--expert-bytes", type=int, default=2629632,
                    help="Bytes per routed expert (default: 2,629,632 = Qwen3.5-122B UD-IQ2_XXS)")
    ap.add_argument("--layers", type=int, default=0, help="Override layer count (0 = from trace)")
    ap.add_argument("--l1-gib", type=float, default=9.5, help="Exclusive L1 VRAM cache capacity (GiB)")
    ap.add_argument("--l2-gib", type=float, default=18.0, help="Exclusive L2 RAM cache capacity (GiB)")
    ap.add_argument("--gpu-ms", type=float, default=14.0, help="GPU compute + runtime ms/tok")
    ap.add_argument("--sweep", action="store_true", help="Run L1/L2, prefetch, and draft-K sweep")
    args = ap.parse_args()

    meta, routes = load_trace(args.trace_dir)
    trace_layers = len(meta["bank_bytes"]) if "bank_bytes" in meta else meta["layers"]
    layers = args.layers or trace_layers
    prompt_steps = meta["prompt"]
    decode_steps = meta["decode"]
    samples = list(range(len(meta["samples"]))) if isinstance(meta.get("samples"), list) else [0]

    # If scaling a 40-layer trace to 48 layers for early estimation, wrap layer indices modulo trace_layers.
    if layers != trace_layers:
        scaled = {}
        for s in samples:
            for step in range(prompt_steps + decode_steps):
                for l in range(layers):
                    scaled[(s, step, l)] = routes[(s, step, l % trace_layers)]
        routes = scaled

    print(f"Trace: {args.trace_dir} | layers={layers} | expert={args.expert_bytes / MIB:.4f} MiB | "
          f"total_bank={layers * 256 * args.expert_bytes / GIB:.2f} GiB")
    hdr = f"{'L1(GiB)':>7} {'L2(GiB)':>7} {'K':>3} {'Pref':>5} {'L1%':>7} {'L1+L2%':>7} {'PCIe/t':>8} {'NVMe/t':>8} {'ms/t':>7} {'tok/s':>7}"
    print(hdr)
    print("-" * len(hdr))

    configs = (
        [
            (args.l1_gib, 14.5, 1, 0.0),
            (args.l1_gib, 18.0, 1, 0.0),
            (args.l1_gib, 20.5, 1, 0.0),
            (11.0, 18.0, 1, 0.0),
            (args.l1_gib, 18.0, 1, 0.70),
            (args.l1_gib, 18.0, 3, 0.70),
            (args.l1_gib, 18.0, 5, 0.70),
            (args.l1_gib, 18.0, 8, 0.70),
        ]
        if args.sweep
        else [(args.l1_gib, args.l2_gib, 1, 0.0)]
    )
    for l1, l2, k, pref in configs:
        r = simulate(routes, samples, prompt_steps, decode_steps, layers,
                     args.expert_bytes, l1, l2, gpu_compute_ms=args.gpu_ms,
                     prefetch_recall=pref, draft_k=k)
        print(f"{r['l1_gib']:7.2f} {r['l2_gib']:7.2f} {r['draft_k']:3d} {r['prefetch_recall']:5.2f} "
              f"{r['l1_hit_pct']:6.2f}% {r['l12_hit_pct']:6.2f}% "
              f"{r['pcie_mib_tok']:7.1f}M {r['nvme_mib_tok']:7.1f}M "
              f"{r['ms_tok']:7.2f} {r['tok_s']:7.2f}")


if __name__ == "__main__":
    main()
