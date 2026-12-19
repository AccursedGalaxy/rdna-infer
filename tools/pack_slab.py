"""Pack a GGUF for rdna-infer. Use --full for qwen35moe or --full-lookup LOOKUP for qwen4exp."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

HEADER = 8192
EXPERTS = 256
BLOCKS = 4096  # 2048 * 512 / 256


def export_metadata(reader, source, directory, verify_only=False):
    def field(key, default=None):
        return reader.fields[key].contents() if key in reader.fields else default

    arch = field("general.architecture")
    prefix = arch + "."
    params = {}
    for key in reader.fields:
        if key.startswith(prefix):
            value = field(key)
            if isinstance(value, (int, float)) or (
                    isinstance(value, list) and all(isinstance(x, (int, float)) for x in value)):
                params[key[len(prefix):]] = value

    pre = field("tokenizer.ggml.pre", field("tokenizer.ggml.model", "gpt2"))
    tokens = field("tokenizer.ggml.tokens")
    types = field("tokenizer.ggml.token_type", [1] * len(tokens))
    merges = field("tokenizer.ggml.merges", [])
    ids = {token: i for i, token in enumerate(tokens)}
    if not tokens or len(ids) != len(tokens) or len(types) != len(tokens):
        raise ValueError("Invalid vocabulary or token types")
    eos = field("tokenizer.ggml.eos_token_id", -1)
    pad = field("tokenizer.ggml.padding_token_id", -1)
    bos = field("tokenizer.ggml.bos_token_id", -1)
    if any(i < -1 or i >= len(tokens) for i in (eos, pad, bos)):
        raise ValueError("Invalid special token ID")
    template = field("tokenizer.chat_template", "")
    qwen4 = arch.startswith("qwen4") or pre == "qwen4" or "Reasoning effort is set to " in template
    qwen35 = not qwen4 and (arch.startswith("qwen35") or pre == "qwen35")
    manifest = {
        "format_version": 1, "name": field("general.name") or source.stem,
        "arch": arch, "context_length": params["context_length"], "vocab_size": len(tokens),
        "bos_token_id": bos, "eos_token_id": eos, "pad_token_id": pad,
        "add_bos_token": field("tokenizer.ggml.add_bos_token", False),
        "add_eos_token": field("tokenizer.ggml.add_eos_token", False),
        "stop_token_ids": list(dict.fromkeys(i for i in (eos, pad) if i >= 0)),
        "tokenizer_file": "tokenizer.bin", "slabs_index": "full.tsv",
        "chat_format": "qwen4" if qwen4 else ("qwen35" if qwen35 else ""),
        "tool_format": "qwen4_xml" if (qwen4 or qwen35) else "",
        "arch_params": params,
    }
    if (directory / "mtp.tsv").is_file():
        manifest["mtp_index"] = "mtp.tsv"

    # Stage both files on the same filesystem before replacing existing metadata.
    with TemporaryDirectory(dir=directory) as tmp:
        index = Path(tmp) / "manifest.json"
        index.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                         encoding="utf-8")
        binary = Path(tmp) / "tokenizer.bin"
        with binary.open("wb") as out:
            def string(value):
                data = value.encode("utf-8")
                out.write(struct.pack("<I", len(data)))
                out.write(data)

            out.write(struct.pack("<8sI", b"RDNATOK1", 1))
            string(pre)
            # Missing IDs use -1. Pair order is the merge rank.
            out.write(struct.pack("<IIiii", len(tokens), len(merges), eos, pad, bos))
            for token, kind in zip(tokens, types):
                string(token)
                out.write(struct.pack("<B", kind))
            for merge in merges:
                left, right = merge.split(" ")
                if left + right not in ids:
                    raise ValueError(f"Missing merge result: {merge!r}")
                out.write(struct.pack("<II", ids[left], ids[right]))
        for path in (binary, index):
            target = directory / path.name
            if verify_only:
                if path.read_bytes() != target.read_bytes():
                    raise ValueError(f"{target}: metadata differs")
            else:
                path.replace(target)


def layout(reader, layer):
    from gguf.quants import IQ2_XXS, IQ3_S, IQ3_XXS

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
    import numpy as np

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
    import numpy as np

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


def slice_pack(reader, lookup, directory, verify_only, full=False, mtp=False, reuse_lookup=None):
    import gguf
    import numpy as np
    from gguf.quants import IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS

    tensors = {t.name: t for t in reader.tensors}
    arch = reader.fields["general.architecture"].contents()
    has_ple = (arch == "qwen4exp")
    prefix_arch = arch + "."
    embd = int(reader.fields[prefix_arch + "embedding_length"].contents())
    ffn_exp = int(reader.fields[prefix_arch + "expert_feed_forward_length"].contents()) if (prefix_arch + "expert_feed_forward_length") in reader.fields else 512
    n_exp = int(reader.fields[prefix_arch + "expert_count"].contents()) if (prefix_arch + "expert_count") in reader.fields else EXPERTS
    vocab = len(reader.fields["tokenizer.ggml.tokens"].contents())
    block_count = int(reader.fields[prefix_arch + "block_count"].contents())
    nextn = int(reader.fields[prefix_arch + "nextn_predict_layers"].contents()) if (prefix_arch + "nextn_predict_layers") in reader.fields else 0
    decode_layers = block_count - nextn
    if not mtp:
        table = None
        if has_ple and not reuse_lookup:
            table = next((t for t in lookup.tensors if t.name == "per_layer_token_embd.weight"), None)
            if table is None:
                raise ValueError("Lookup GGUF is missing per_layer_token_embd.weight")
        output = tensors["output.weight"]
        if tuple(output.shape) != (embd, vocab) or output.tensor_type.name not in ("Q6_K", "Q5_K", "Q4_K", "Q8_0", "IQ4_XS"):
            raise ValueError(f"Unexpected projection: {output.shape} {output.tensor_type.name}")
        if table is not None and (table.shape[0] != 128 or table.tensor_type.name != "Q8_0"):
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
                    tensor = tensors.get(key) if mtp else tensors.get(key, table if (table is not None and key == table.name) else None)
                    qtype = int(tensor.tensor_type) if tensor is not None else -1
                    if key.endswith("conv1d.weight") and qtype == int(gguf.GGMLQuantizationType.F16):
                        qtype = int(gguf.GGMLQuantizationType.F32)
                    line += f" {qtype}"
                print(line, flush=True)
                entries.append(line)
                offset += size
            if any(src.read()):
                raise ValueError(f"{path}: nonzero padding")

    def part(t, count=1):
        if t.name.endswith("conv1d.weight") and t.tensor_type == gguf.GGMLQuantizationType.F16:
            arr = t.data.view(np.float16).astype(np.float32)
            return t.name, arr.view('u1').reshape(count, -1)
        return t.name, t.data.view('u1').reshape(count, -1)

    dense = []
    grids = (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S)
    if full:
        grids += (IQ3_XXS,)
    allowed = {gguf.GGMLQuantizationType.Q4_K} if mtp else (
        {q.qtype for q in grids} | {
            gguf.GGMLQuantizationType.IQ4_XS,
            gguf.GGMLQuantizationType.Q4_K,
            gguf.GGMLQuantizationType.Q6_K,
        }
    )
    for layer in ([decode_layers] if mtp else range(decode_layers if full else 4)):
        prefix = f"blk.{layer}."
        routed = []
        for plane in ("gate", "up", "down"):
            t = tensors[prefix + f"ffn_{plane}_exps.weight"]
            shape = (ffn_exp, embd) if plane == "down" else (embd, ffn_exp)
            if tuple(t.shape) != (*shape, n_exp) or t.tensor_type not in allowed:
                raise ValueError(f"Unexpected expert tensor {t.name}: {t.shape} {t.tensor_type.name}")
            routed.append(part(t, n_exp))
        slab(f"bank{layer}", routed)
        dense.extend(part(t) for k, t in tensors.items()
                     if k.startswith(prefix) and "_exps.weight" not in k)
    if full:
        if has_ple:
            for field in ("norm", "down", "up"):
                dense.append(part(tensors[f"output_hc_{field}.weight"]))
        else:
            dense.append(part(tensors["output_norm.weight"]))
        emb = tensors["token_embd.weight"]
        if tuple(emb.shape) != (embd, vocab):
            raise ValueError("Unexpected token embeddings")
        if emb.tensor_type.name == "BF16":
            slab("embedding", [part(emb)])
        else:
            # Dequantize quantized token embeddings (e.g. Q4_K, Q5_K) to BF16 in chunks at pack time.
            emb_path = directory / "embedding.slab"
            rows_n = vocab
            row_bytes = emb.data.nbytes // rows_n
            bf16_row_bytes = embd * 2
            raw_rows = emb.data.view("u1").reshape(rows_n, row_bytes)
            digest = hashlib.sha256()
            chunk_rows = 4096
            if not verify_only:
                with emb_path.open("xb") as dst:
                    for r0 in range(0, rows_n, chunk_rows):
                        r1 = min(rows_n, r0 + chunk_rows)
                        f32 = gguf.quants.dequantize(raw_rows[r0:r1], emb.tensor_type).astype(np.float32)
                        u32 = f32.view(np.uint32)
                        # Round-to-nearest-even FP32 -> BF16
                        u32 = u32 + ((u32 >> 16) & 1) + 0x7fff
                        bf16 = (u32 >> 16).astype(np.uint16).tobytes()
                        dst.write(bf16)
                        digest.update(bf16)
                    dst.truncate((dst.tell() + 4095) & ~4095)
            else:
                with emb_path.open("rb") as src:
                    for r0 in range(0, rows_n, chunk_rows):
                        chunk = src.read(min(chunk_rows, rows_n - r0) * bf16_row_bytes)
                        digest.update(chunk)
            total_emb = rows_n * bf16_row_bytes
            if emb_path.stat().st_size != (total_emb + 4095) & ~4095:
                raise ValueError(f"{emb_path}: wrong length")
            line = f"token_embd.weight embedding 0 {total_emb} 1 {total_emb} {digest.hexdigest()} {int(gguf.GGMLQuantizationType.BF16)}"
            print(line, flush=True)
            entries.append(line)
    if mtp:
        slab("nextn", dense)
        index = directory / "mtp.tsv"
    else:
        for quant in grids:
            quant.init_grid()
            dense.append((quant.__name__, quant.grid.astype("i1").reshape(1, -1)))
        if has_ple:
            fields = ("layer_multipliers", "head_offsets", "head_vocab_sizes")
            for key in fields:
                values = reader.fields["qwen4exp.ple." + key].contents()
                dense.append((key, np.asarray(values, dtype="<u8").view('u1').reshape(1, -1)))
        slab("dense", dense)
        slab("output", [part(output)])
        if has_ple:
            if reuse_lookup:
                dst_lookup = directory / "lookup.slab"
                if not verify_only:
                    dst_lookup.symlink_to(reuse_lookup.resolve())
                size = dst_lookup.stat().st_size
                line = f"per_layer_token_embd.weight lookup 0 {size} 1 {size} reused {int(gguf.GGMLQuantizationType.Q8_0)}"
                print(line, flush=True)
                entries.append(line)
            else:
                slab("lookup", [part(table)])
        index = directory / ("full.tsv" if full else "slice.tsv")
    content = "\n".join(entries) + "\n"
    if verify_only:
        if index.read_text() != content:
            raise ValueError("Slice index differs")
    else:
        with index.open("x") as dst:
            dst.write(content)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Packing requires gguf and numpy. Without a mode, only the layer 0 and 37 probe files are packed.")
    parser.add_argument("gguf", type=Path, help="Input model GGUF")
    parser.add_argument("directory", type=Path, help="Output bundle directory")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing pack")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--meta-only", action="store_true", help="Export only manifest and tokenizer")
    mode.add_argument("--mtp-only", action="store_true", help="Pack only the Block 40 sidecar")
    mode.add_argument("--slice-lookup", type=Path, help="Pack layers 0–3, lookup and projection")
    mode.add_argument("--full", action="store_true", help="Pack all decode layers and head (no PLE lookup)")
    mode.add_argument("--full-lookup", type=Path, metavar="LOOKUP", help="Pack all decode layers with the n-gram lookup GGUF")
    mode.add_argument("--reuse-lookup", type=Path, help="Pack all 40 decode layers and symlink an existing lookup.slab")
    args = parser.parse_args()
    for path in (args.gguf, args.slice_lookup, args.full_lookup, args.reuse_lookup):
        if path and not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.verify_only and not args.directory.is_dir():
        parser.error(f"Bundle directory not found: {args.directory}")
    return args


def main(args):
    import gguf

    reader = gguf.GGUFReader(args.gguf)
    arch = reader.fields["general.architecture"].contents()
    if arch not in ("qwen4exp", "qwen35moe"):
        raise ValueError(f"Unsupported architecture {arch!r}. Expected qwen35moe or qwen4exp")
    if arch == "qwen4exp" and args.full:
        raise ValueError("qwen4exp needs --full-lookup LOOKUP.gguf or --reuse-lookup lookup.slab")
    if arch == "qwen35moe" and (args.full_lookup or args.reuse_lookup):
        raise ValueError("Use --full for qwen35moe. It has no external lookup")
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.meta_only:
        export_metadata(reader, args.gguf, args.directory, args.verify_only)
        return
    if args.mtp_only:
        slice_pack(reader, None, args.directory, args.verify_only, mtp=True)
        return
    if args.full or args.slice_lookup or args.full_lookup or args.reuse_lookup:
        lreader = gguf.GGUFReader(args.slice_lookup or args.full_lookup) if (args.slice_lookup or args.full_lookup) else None
        is_full = bool(args.full or args.full_lookup or args.reuse_lookup)
        slice_pack(reader, lreader, args.directory, args.verify_only,
                   is_full, reuse_lookup=args.reuse_lookup)
        if is_full and not args.verify_only:
            export_metadata(reader, args.gguf, args.directory)
        return
    for layer in (0, 37):
        path = args.directory / f"layer{layer}.slab"
        header, planes, stride = layout(reader, layer)
        if not args.verify_only:
            pack(path, header, planes)
        verify(path, header, planes, stride)
        if not args.verify_only:
            reference(path.with_suffix(".bin"), planes)


if __name__ == "__main__":
    args = parse_args()
    try:
        main(args)
    except ImportError as exc:
        raise SystemExit(f"pack_slab.py: {exc}. Install or update gguf and numpy in a virtual environment")
    except KeyError as exc:
        raise SystemExit(f"pack_slab.py: missing GGUF field or tensor {exc}. Check the model and its shards")
    except StopIteration:
        raise SystemExit("pack_slab.py: missing probe tensor. Use --full or --full-lookup for inference")
    except FileExistsError as exc:
        raise SystemExit(f"pack_slab.py: {exc}. Choose a fresh directory or use --verify-only")
    except (OSError, ValueError, TypeError, IndexError, OverflowError, struct.error, NotImplementedError) as exc:
        raise SystemExit(f"pack_slab.py: {exc}")
