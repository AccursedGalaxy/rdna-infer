"""Replay the three incoming layer-zero history taps from the 4K and 16K prompts."""
import argparse
from pathlib import Path

import numpy as np


def quantize(x):
    x = x.reshape(len(x), -1, 32)
    d = np.max(abs(x), axis=-1, keepdims=True) / 127
    q = np.rint(np.divide(x, d, out=np.zeros_like(x), where=d != 0))
    return q, half(d), half(q.sum(-1, keepdims=True) * d)


def half(x):
    return x.astype("<f2").astype("<f4")


def fma(a, b, c):
    return (a.astype("<f8") * b + c).astype("<f4")


def reduce_lanes(acc):
    if acc.shape[-1] == 256:
        acc = acc.reshape(*acc.shape[:-1], 4, 64)
    while acc.shape[-1] > 1:
        acc = acc[..., ::2] + acc[..., 1::2]
    return acc[..., 0]


def replay(slabs, tokens, narrow):
    offsets = {fields[0]: int(fields[2]) for line in (slabs / "full.tsv").read_text().splitlines()
               if (fields := line.split())[1] == "dense"}

    def weight(name, count, dtype="u1"):
        return np.fromfile(slabs / "dense.slab", dtype, count, offset=offsets["blk.0." + name + ".weight"])

    def mixer(name, x, rows):
        a = weight(name, rows * x.shape[1] // 32 * 34, "i1").reshape(rows, -1, 34)
        q, d, _ = quantize(x)
        scale = a[:, :, :2].view("<f2").astype("<f4")
        lanes = (256 if rows == 260 else 64) if narrow else 1
        width = 8 if narrow else 32
        parts = x.shape[1] // width
        weights = a[:, :, 2:].astype("<f4").reshape(rows, parts, width)
        dots = np.einsum("tpk,rpk->trp", q.reshape(len(x), parts, width), weights)
        acc = np.zeros((len(x), rows, lanes), "<f4")
        for j in range(0, parts, lanes):
            span = min(parts-j, lanes)
            blocks = np.arange(j, j+span) * width // 32
            acc[:, :, :span] = fma(dots[:, :, j:j+span] * scale[:, blocks, 0],
                                   d[:, None, blocks, 0], acc[:, :, :span])
        acc = reduce_lanes(acc)
        if lanes == 256:
            return ((acc[:, :, 0] + acc[:, :, 1]) + acc[:, :, 2]) + acc[:, :, 3]
        return acc

    x = np.stack([np.fromfile(slabs / "embedding.slab", "<u2", 2048, offset=int(i)*4096)
                  for i in tokens])
    x = (x.astype("<u4") << 16).view("<f4")
    x = np.tile(x / np.sqrt((x*x).mean(1, keepdims=True) + 1e-6), (1, 4))
    x *= weight("hc_attn_norm", 8192, "<f4")
    down = mixer("hc_attn_down_inject", x, 260)[:, :256] * 0.25
    gate = mixer("hc_attn_up", down / (1 + np.exp(-down)), 8192)
    q, d, s = quantize((x / (1 + np.exp(-gate))).reshape(len(x), 4, -1).mean(1))

    a = weight("attn_qkv_gate", 8192 * 8 * 144).reshape(8192, 8, 144)
    meta = a[:, :, 4:16]
    lo, hi, tail = np.split(meta, 3, axis=2)
    scales = a[:, :, :2].view("<f2").astype("<f4") * np.concatenate(
        (lo & 63, (lo >> 6)*16 + (tail & 15)), axis=2)
    mins = a[:, :, 2:4].view("<f2").astype("<f4") * np.concatenate(
        (hi & 63, (hi >> 6)*16 + (tail >> 4)), axis=2)
    packed = a[:, :, 16:].reshape(8192, 8, 4, 32)
    w = np.stack((packed & 15, packed >> 4), axis=3).reshape(8192, 64, 32).astype("<f4")
    if not narrow:
        scales, mins = half(scales), half(mins)
    lanes = 64 if narrow else 1
    width = 16 if narrow else 32
    acc = np.zeros((len(tokens), 8192, lanes), "<f4")
    for j in range(2048 // width):
        i, at = divmod(j * width, 32)
        dot = np.einsum("tk,rk->tr", q[:, i, at:at+width], w[:, i, at:at+width])
        part = fma(d[:, i] * scales.reshape(-1, 64)[:, i], dot, acc[:, :, j % lanes])
        acc[:, :, j % lanes] = fma(-mins.reshape(-1, 64)[:, i], s[:, i] * (width/32), part)
    return reduce_lanes(acc).T.copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slabs", type=Path)
    parser.add_argument("fixtures", type=Path)
    args = parser.parse_args()
    for depth in (4, 16):
        root = args.fixtures / f"c{depth}"
        batch = (args.fixtures / f"{depth}.txt").read_text().splitlines()[-1].split()
        ids = np.fromfile(root / "tokens.bin", "<u4")[-4:-1]
        np.testing.assert_array_equal(ids, np.array(batch[-3:], "<u4"))
        actual = replay(args.slabs, ids, len(batch) <= 8)
        expected = np.fromfile(root / "conv_state_at-0.bin", "<u4").reshape(8192, 3)
        np.testing.assert_array_equal(actual.view("<u4"), expected)
        print(f"depth={depth}K batch={len(batch)} history={expected.size} bit_diffs=0")


if __name__ == "__main__":
    main()
