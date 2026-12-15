"""Pack Swift expert banks using the pinned offline gguf-py reader and grids."""
import argparse
import hashlib
import struct
from pathlib import Path

import gguf
import numpy as np
from gguf.quants import IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS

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


def slice_pack(reader, lookup, directory, verify_only, full=False, mtp=False):
    tensors = {t.name: t for t in reader.tensors}
    if not mtp:
        table, = (t for t in lookup.tensors if t.name == "per_layer_token_embd.weight")
        output = tensors["output.weight"]
        if tuple(output.shape) != (2048, 248320) or output.tensor_type.name != "Q6_K":
            raise ValueError("Unexpected projection")
        if table.shape[0] != 128 or table.tensor_type.name != "Q8_0":
            raise ValueError("Unexpected lookup")
    entries = []

    def slab(name, parts):
        path = directory / (name + ".slab")
        # Parts have equal record counts. Interleave gate, up and down by expert.
        count = len(parts[0][1])
        sizes = [data.nbytes // count for _, data in parts]
        stride = sum(sizes)
        if not verify_only:
            with path.open("xb") as dst:
                for i in range(count):
                    for _, data in parts:
                        dst.write(memoryview(data[i]).cast("B"))
                dst.truncate((dst.tell() + 4095) & ~4095)
        if path.stat().st_size != (stride * count + 4095) & ~4095:
            raise ValueError(f"{path}: wrong length")
        offset = 0
        with path.open("rb") as src:
            for (key, data), size in zip(parts, sizes):
                digest = hashlib.sha256()
                for i in range(count):
                    src.seek(offset + i * stride)
                    original = memoryview(data[i]).cast("B")
                    for j in range(0, size, 4 << 20):
                        chunk = original[j:j+(4 << 20)]
                        raw = src.read(len(chunk))
                        if not np.array_equal(np.frombuffer(raw, 'u1'), np.frombuffer(chunk, 'u1')):
                            raise ValueError(f"{key}: inverse mismatch in record {i} at chunk {j}")
                        digest.update(raw)
                if digest.digest() != hashlib.sha256(data).digest():
                    raise ValueError(f"{key}: SHA-256 mismatch")
                line = f"{key} {name} {offset} {size} {count} {stride} {digest.hexdigest()}"
                if full or mtp:
                    tensor = tensors.get(key) if mtp else tensors.get(key, table if key == table.name else None)
                    line += f" {int(tensor.tensor_type) if tensor is not None else -1}"
                print(line, flush=True)
                entries.append(line)
                offset += size
            if any(src.read()):
                raise ValueError(f"{path}: nonzero padding")

    def part(t, count=1):
        return t.name, t.data.view('u1').reshape(count, -1)

    dense = []
    grids = (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S)
    if full:
        grids += (IQ3_XXS,)
    allowed = {gguf.GGMLQuantizationType.Q4_K} if mtp else {q.qtype for q in grids}
    for layer in ([40] if mtp else range(40 if full else 4)):
        prefix = f"blk.{layer}."
        routed = []
        for plane in ("gate", "up", "down"):
            t = tensors[prefix + f"ffn_{plane}_exps.weight"]
            shape = (512, 2048) if plane == "down" else (2048, 512)
            if tuple(t.shape) != (*shape, EXPERTS) or t.tensor_type not in allowed:
                raise ValueError(f"Unexpected expert tensor {t.name}")
            routed.append(part(t, EXPERTS))
        slab(f"bank{layer}", routed)
        dense.extend(part(t) for k, t in tensors.items()
                     if k.startswith(prefix) and "_exps.weight" not in k)
    if full:
        for field in ("norm", "down", "up"):
            dense.append(part(tensors[f"output_hc_{field}.weight"]))
        emb = tensors["token_embd.weight"]
        if tuple(emb.shape) != (2048, 248320) or emb.tensor_type.name != "BF16":
            raise ValueError("Unexpected token embeddings")
        slab("embedding", [part(emb)])
    if mtp:
        slab("nextn", dense)
        index = directory / "mtp.tsv"
    else:
        for quant in grids:
            quant.init_grid()
            dense.append((quant.__name__, quant.grid.astype("i1").reshape(1, -1)))
        fields = ("layer_multipliers", "head_offsets", "head_vocab_sizes")
        for key in fields:
            values = reader.fields["qwen4exp.ple." + key].contents()
            dense.append((key, np.asarray(values, dtype="<u8").view('u1').reshape(1, -1)))
        slab("dense", dense)
        slab("output", [part(output)])
        slab("lookup", [part(table)])
        index = directory / ("full.tsv" if full else "slice.tsv")
    content = "\n".join(entries) + "\n"
    if verify_only:
        if index.read_text() != content:
            raise ValueError("Slice index differs")
    else:
        with index.open("x") as dst:
            dst.write(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mtp-only", action="store_true", help="Pack only the Block 40 sidecar")
    mode.add_argument("--slice-lookup", type=Path, help="Pack layers 0–3, lookup and projection")
    mode.add_argument("--full-lookup", type=Path, help="Pack all 40 decode layers and the head")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    reader = gguf.GGUFReader(args.gguf)
    if args.mtp_only:
        slice_pack(reader, None, args.directory, args.verify_only, mtp=True)
        raise SystemExit(0)
    if args.slice_lookup or args.full_lookup:
        slice_pack(reader, gguf.GGUFReader(args.slice_lookup or args.full_lookup),
                   args.directory, args.verify_only, bool(args.full_lookup))
        raise SystemExit(0)
    for layer in (0, 37):
        path = args.directory / f"layer{layer}.slab"
        header, planes, stride = layout(reader, layer)
        if not args.verify_only:
            pack(path, header, planes)
        verify(path, header, planes, stride)
        if not args.verify_only:
            reference(path.with_suffix(".bin"), planes)
