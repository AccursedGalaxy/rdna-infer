"""Pack Swift expert banks using the pinned offline gguf-py reader and grids."""
import argparse
import hashlib
import struct
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import IQ2_XXS, IQ3_S, IQ3_XXS

HEADER = 8192
EXPERTS = 256
BLOCKS = 4096  # 2048 * 512 / 256


def layout(reader, layer):
    header = bytearray(HEADER)
    planes = []
    stride = 0
    grids = (IQ2_XXS, IQ2_XXS, IQ3_S) if layer == 0 else (IQ3_XXS,) * 3
    for i, (name, quant) in enumerate(zip(("gate", "up", "down"), grids)):
        key = f"blk.{layer}.ffn_{name}_exps.weight"
        tensor = next(t for t in reader.tensors if t.name == key)
        width, rows = (2048, 512) if i < 2 else (512, 2048)
        if tuple(tensor.shape) != (width, rows, EXPERTS) or tensor.tensor_type != quant.qtype:
            raise ValueError(f"unexpected tensor {key}")
        blocks = tensor.data.reshape(EXPERTS, BLOCKS, -1)
        size = blocks.shape[-1]
        digest = hashlib.sha256(blocks).digest()
        grid_offset = 6144 if quant == IQ3_S else 4096
        quant.init_grid()
        grid = quant.grid.astype('u1').tobytes()
        header[grid_offset:grid_offset + len(grid)] = grid
        struct.pack_into("<6I32s", header, 32 + 56*i, quant.qtype, width, rows,
                         stride, size, grid_offset, digest)
        print(key, quant.qtype.name, digest.hex())
        planes.append((blocks, quant))
        stride += size * BLOCKS
    struct.pack_into("<8s6I", header, 0, b"RDNAMOE1", HEADER, layer, EXPERTS, stride, 256, 3)
    return header, planes, stride


def pack(path, header, planes):
    with path.open("wb") as out:
        out.write(header)
        for expert in range(EXPERTS):
            for blocks, _ in planes:
                # Keep the 16-bit scales separate so every payload starts on a word.
                out.write(blocks[expert, :, :2].tobytes())
                out.write(blocks[expert, :, 2:].tobytes())


def verify(path, header, planes, stride):
    with path.open("rb") as src:
        if src.read(HEADER) != header:
            raise ValueError("header mismatch")
        for expert in range(EXPERTS):
            for blocks, quant in planes:
                expected = blocks[expert]
                raw = np.frombuffer(src.read(expected.nbytes), dtype='u1')
                restored = np.empty_like(expected)
                restored[:, :2] = raw[:2*BLOCKS].reshape(BLOCKS, 2)
                restored[:, 2:] = raw[2*BLOCKS:].reshape(BLOCKS, -1)
                if not np.array_equal(restored, expected):
                    raise ValueError(f"{path}: expert {expert} {quant.qtype.name} differs")
        if src.read(1):
            raise ValueError("trailing data")
    print(path, f"round_trip_bytes={stride * EXPERTS} mismatches=0")


def reference(path, planes):
    # Independent dequantization of original GGUF blocks with the Wave32 sum order.
    def matvec(plane, x):
        blocks, quant = planes[plane]
        weights = quant.dequantize(blocks[expert]).reshape(-1, x.size)
        products = (weights * x).reshape(len(weights), -1, 32, 8)
        lanes = np.zeros((len(weights), 32), dtype=np.float32)
        for block in products.transpose(1, 3, 0, 2):
            for values in block:
                lanes += values
        for half in (16, 8, 4, 2, 1):
            lanes[:, :half] += lanes[:, half:2*half]
        return lanes[:, 0]

    x = ((np.arange(2048) * 73 + 19) % 257 - 128).astype(np.float32) / 128
    with path.open("wb") as out:
        x.tofile(out)
        for expert in range(8):
            gate, up = matvec(0, x), matvec(1, x)
            hidden = gate / (1 + np.exp(-gate.astype(np.float64)).astype(np.float32)) * up
            for values in (gate, up, hidden, matvec(2, hidden)):
                values.tofile(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(args.gguf)
    for layer in (0, 37):
        path = args.directory / f"layer{layer}.slab"
        header, planes, stride = layout(reader, layer)
        if not args.verify_only:
            pack(path, header, planes)
        verify(path, header, planes, stride)
        if not args.verify_only:
            reference(path.with_suffix(".bin"), planes)
