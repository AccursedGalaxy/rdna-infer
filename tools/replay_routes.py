"""Emit one row per decode layer: expert bytes, miss mask, eight route IDs."""
import argparse
from collections import OrderedDict
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

MIB = 1 << 20
CAPACITY = 8532 * MIB


def load(directory):
    meta = json.loads((directory / "trace.json").read_text())
    raw = gzip.decompress((directory / "routes.csv.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest() != meta["routes_sha256"]:
        raise ValueError("routing checksum mismatch")
    banks = meta["bank_bytes"]
    if (len(banks), len(meta["samples"]), meta["prompt"], meta["decode"],
            meta["experts"], meta["k"]) != (40, 2, 512, 64, 256, 8):
        raise ValueError("unexpected trace dimensions")
    if any(not size or size % (256 * 4096) for size in banks):
        raise ValueError("unaligned expert")
    routes = {}
    for line in raw.splitlines():
        sample, step, layer, *ids = map(int, line.split(b","))
        key = sample, step, layer
        if key in routes or len(ids) != 8 or len(set(ids)) != 8 or min(ids) < 0 or max(ids) >= 256:
            raise ValueError(f"invalid route {key}")
        routes[key] = ids
    if len(routes) != 2 * 576 * 40:
        raise ValueError("unexpected route count")
    return [size // 256 for size in banks], routes


def replay(out, sizes, routes, sample, warm):
    lru = OrderedDict()
    used = 0
    totals = []
    for step in range(0 if warm else 512, 576):
        demand = 0
        for layer, size in enumerate(sizes):
            ids = routes[sample, step, layer]
            if step >= 512:
                mask = sum(1 << i for i, expert in enumerate(ids) if (layer, expert) not in lru)
                print(size, mask, *ids, file=out)
                demand += size * mask.bit_count()
            # Match the study's within-group LRU order, preserving routing order above.
            for expert in sorted(ids):
                key = layer, expert
                if key in lru:
                    lru.move_to_end(key)
                else:
                    while used + size > CAPACITY:
                        used -= lru.popitem(last=False)[1]
                    lru[key] = size
                    used += size
        if step >= 512:
            totals.append(demand / MIB)
    print("warm" if warm else "cold", sample, f"mean_MiB={mean(totals):.4f}",
          f"p95_MiB={sorted(totals)[60]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sizes, routes = load(args.directory)
    with args.output.open("w") as out:
        for warm in (True, False):
            for sample in range(2):
                replay(out, sizes, routes, sample, warm)
