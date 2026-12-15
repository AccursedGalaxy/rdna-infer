"""Reject incomplete or perturbed single-position Swift captures before replay."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def read(directory, name, size=None, dtype="<f4"):
    path = directory / (name + ".bin")
    values = np.fromfile(path, dtype=dtype)
    if path.stat().st_size != values.nbytes or (size is not None and values.size != size):
        raise ValueError(f"{path}: wrong length {values.size}, expected {size}")
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{path}: empty or nonfinite")
    return values


def compare(first, other, names):
    errors = []
    for name in sorted(names):
        a, b = (directory / name for directory in (first, other))
        if a.read_bytes() != b.read_bytes():
            errors.append(name)
            if name.endswith("logits.bin"):
                x, y = (np.fromfile(p, "<f4") for p in (a, b))
                if x.size == y.size == 248320:
                    print(name, "bit_mismatches", np.count_nonzero(x.view("u4") != y.view("u4")),
                          "top5", np.argsort(-x, kind="stable")[:5], np.argsort(-y, kind="stable")[:5])
    if errors:
        raise ValueError(f"{first} vs {other}: changed {errors}")
    print(f"{first} vs {other}: {len(names)} files identical")


def validate(directory):
    ids = read(directory, "tokens", dtype="<i4")
    if len(ids) < 2 or np.any((ids < 0) | (ids >= 248320)):
        raise ValueError("Invalid token stream")
    if ids[-1] != read(directory, "prompt_logits", 248320).argmax():
        raise ValueError("Decode input differs from greedy winner")
    logits = read(directory, "logits", 248320)
    if logits.tobytes() != read(directory, "result_output", 248320).tobytes():
        raise ValueError("Raw output changed before readback")
    print("tokens", ids, "top5", np.argsort(-logits, kind="stable")[:5])
    for key in ("hc_init", "l_last-36", "h_nextn"):
        read(directory, key, 8192)
    read(directory, "result_norm", 2048)
    read(directory, "ple_embd", 2048)
    read(directory, "ple_conv_out-1", 8192)
    for layer in (0, 1, 2, 3, 37):
        for key, size in (("l_last", 8192), ("hc_combine", 8192), ("hc_mixed", 2048),
                          ("ffn_moe_logits", 256), ("ffn_moe_gate", 4096), ("ffn_moe_up", 4096),
                          ("ffn_moe_swiglu", 4096), ("ffn_moe_down", 16384),
                          ("ffn_moe_weighted", 16384), ("ffn_moe_out", 2048),
                          ("ffn_shexp", 2048), ("ffn_shexp_gated", 2048), ("ffn_out", 2048)):
            read(directory, f"{key}-{layer}", size)
        read(directory, f"hc_mixed-{layer}.2", 2048)
        route = read(directory, f"ffn_moe_topk-{layer}", 8, "<i4")
        weights = read(directory, f"ffn_moe_weights_norm-{layer}", 8)
        if len(set(route)) != 8 or route.min() < 0 or route.max() >= 256:
            raise ValueError(f"Bad expert IDs at layer {layer}")
        if weights.min() < 0 or abs(weights.sum(dtype="f8") - 1) > 1e-6:
            raise ValueError(f"Bad normalized weights at layer {layer}")
        if layer < 3:
            key = f"conv_state_at-{layer}"
            if layer == 1:
                read(directory, key, 8192 * 9)  # Dilated lookup convolution
                key += ".2"
            history = read(directory, key, 8192 * 3)
            window = read(directory, f"conv_input-{layer}", 8192 * 4)
            if window.reshape(-1, 4)[:, :3].tobytes() != history.tobytes():
                raise ValueError(f"GDN history disagrees with convolution input at layer {layer}")
            for key in ("state_predelta", "new_state"):
                read(directory, f"{key}-{layer}", 128 * 128 * 32)
    for kind in ("k", "v"):
        read(directory, f"cache_{kind}-3", len(ids) * 2 * 8 * 34, "u1")
    read(directory, "indexer_top_k-3", dtype="<i4")
    rows = read(directory, "indexer_sel_rows-3", dtype="<i4")
    if np.any(rows < -1) or not np.array_equal(np.sort(rows[rows >= 0]), np.arange(len(ids))):
        raise ValueError("Expected complete short-context selection")


def check(first, second, group, plain):
    if len({d.resolve() for d in (first, second, group, plain)}) != 4:
        raise ValueError("Use four independent run directories")
    files = {f.name for f in first.iterdir()}
    if not files or files != {f.name for f in second.iterdir()}:
        raise ValueError("Full captures have different or empty file sets")
    compare(first, second, files)
    validate(first)
    common = {"tokens.bin", "prompt_logits.bin", "logits.bin"}
    boundaries = {"hc_init", "h_nextn", "result_norm", "result_output"}
    boundaries.update(f"l_last-{i}" for i in (0, 1, 2, 3, 36, 37))
    compare(first, group, common | {k + ".bin" for k in boundaries})
    compare(first, plain, common)
    for name in sorted(files):
        print(hashlib.sha256((first / name).read_bytes()).hexdigest(), name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("first", "second", "group", "plain"):
        parser.add_argument(arg, type=Path)
    check(**vars(parser.parse_args()))
