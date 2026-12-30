"""Pack a GGUF for rdna-infer. Use --full for qwen35moe or NemoChonk Nano, --full-lookup LOOKUP for qwen4exp."""
import argparse
import hashlib
import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

HEADER = 8192
EXPERTS = 256
BLOCKS = 4096  # 2048 * 512 / 256


def nano_banks(params):
    widths = params["expert_feed_forward_length"]
    if (params["block_count"] != 40 or len(widths) != 40 or
            params.get("nextn_predict_layers", 0) or params["embedding_length"] != 3072 or
            params["expert_count"] != 512 or params["expert_used_count"] != 10 or
            params["moe_latent_size"] != 768 or params["router_bias_space"] != "score" or
            widths.count(4096) != 28 or any(w not in (0, 4096) for w in widths)):
        raise ValueError("Unsupported NemoChonk Nano text geometry")
    return [i for i, width in enumerate(widths) if width]


def tensor_shape(t):
    # Some converters serialize all four GGML dimensions.
    dims = list(t.shape)
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    return tuple(dims)


def export_metadata(reader, source, directory, verify_only=False):
    def field(key, default=None):
        return reader.fields[key].contents() if key in reader.fields else default

    arch = field("general.architecture")
    prefix = arch + "."
    params = {}
    for key in reader.fields:
        if key.startswith(prefix):
            value = field(key)
            if key == "nemochonk.router_bias_space" or isinstance(value, (int, float)) or (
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
    if arch == "nemochonk":
        nano_banks(params)
        if pre != "tekken-num3" or (bos, eos, pad) != (1, 2, 11) or len(tokens) != 262144:
            raise ValueError("Unexpected NemoChonk tokenizer")
        manifest.update(chat_format="nemochonk", tool_format="", stop_token_ids=[eos])
    elif (directory / "mtp.tsv").is_file():
        manifest["mtp_index"] = "mtp.tsv"
    if (directory / "vision.tsv").is_file() and (directory / "manifest.json").is_file():
        try:
            existing = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            if "vision_index" in existing:
                manifest["vision_index"] = existing["vision_index"]
            if "vision_params" in existing:
                manifest["vision_params"] = existing["vision_params"]
        except (OSError, ValueError):
            pass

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
    from gguf.quants import IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS

    tensors = {t.name: t for t in reader.tensors}
    arch = reader.fields["general.architecture"].contents()
    has_ple = (arch == "qwen4exp")
    prefix_arch = arch + "."
    embd = int(reader.fields[prefix_arch + "embedding_length"].contents())
    nano = arch == "nemochonk"
    if nano:
        params = {k[len(prefix_arch):]: v.contents() for k, v in reader.fields.items() if k.startswith(prefix_arch)}
        if not mtp:
            banks = nano_banks(params)
        ffn_exp = 4096
    else:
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
        if tensor_shape(output) != (embd, vocab) or output.tensor_type.name not in ("Q6_K", "Q5_K", "Q4_K", "Q8_0", "IQ4_XS"):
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

    if nano and mtp:
        if (block_count, nextn, embd, vocab, n_exp, params["expert_used_count"],
                params["moe_latent_size"], params["attention.head_count_kv"][-1]) != (41, 1, 3072, 262144, 512, 10, 768, 1):
            raise ValueError("Unexpected Nano MTP geometry")
        expected = {"token_embd.weight": ("Q8_0", (3072, vocab)), "output.weight": ("Q8_0", (3072, vocab))}
        for key, shape in {
            "attn_k": (3072, 256), "attn_v": (3072, 256), "attn_q": (3072, 4096),
            "attn_output": (4096, 3072), "ffn_latent_down": (3072, 768), "ffn_latent_up": (768, 3072),
            "ffn_up_shexp": (3072, 4096), "ffn_down_shexp": (4096, 3072),
            "indexer.attn_k": (3072, 128), "indexer.attn_q_b": (3072, 512), "nextn.eh_proj": (6144, 3072)
        }.items():
            expected[f"blk.40.{key}.weight"] = ("Q8_0", shape)
        for key in ("attn_norm", "ffn_norm", "ffn_pre_exp_norm", "nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm"):
            expected[f"blk.40.{key}.weight"] = ("F32", (3072,))
        for name, length in (("q", 3072), ("k", 128)):
            for kind in ("weight", "bias"):
                expected[f"blk.40.indexer.{name}_norm.{kind}"] = ("F32", (length,))
        for key, shape in {"ffn_gate_inp.weight": (3072, 512), "exp_probs_b.bias": (512,),
                           "ffn_routed_norm.weight": (768,), "indexer.proj.weight": (3072, 4)}.items():
            expected["blk.40." + key] = ("F32", shape)
        for side, shape in (("up", (768, 4096, 512)), ("down", (4096, 768, 512))):
            expected[f"blk.40.ffn_{side}_exps.weight"] = ("MXFP4", shape)
        if len(reader.tensors) != len(expected) or any(
                (t.tensor_type.name, tensor_shape(t)) != expected.get(t.name) for t in reader.tensors
        ) or tensors.keys() != expected.keys():
            raise ValueError("Unexpected Nano MTP tensors")
        slab("mtp_embedding", [part(tensors["token_embd.weight"])])
        for side in ("up", "down"):
            slab("mtp_" + side, [part(tensors[f"blk.40.ffn_{side}_exps.weight"], 512)])
        slab("mtp_dense", [part(t) for t in tensors.values() if t.name != "token_embd.weight"
                           and not t.name.endswith("_exps.weight")])
        index = directory / "mtp.tsv"
        content = "\n".join(entries) + "\n"
        if verify_only:
            if index.read_text() != content:
                raise ValueError("MTP index differs")
        else:
            with index.open("x") as dst:
                dst.write(content)
        return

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
    if nano:
        grids = (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S)
        allowed = {q.qtype for q in grids}
        expected = {f"blk.{layer}.ffn_{plane}_exps.weight" for layer in banks for plane in ("up", "down")}
        mx = output.tensor_type.name == "Q8_0"
        if mx:
            allowed = {gguf.GGMLQuantizationType.MXFP4}
            grids = ()
            if any(k not in expected and t.tensor_type.name not in ("F32", "Q8_0") for k, t in tensors.items()):
                raise ValueError("Unexpected Nano MXFP4 dense type")
        elif output.tensor_type.name != "Q5_K":
            raise ValueError("Expected Nano Q5_K or Q8_0 output")
        if (len(tensors) != len(reader.tensors) or expected != {k for k in tensors if "_exps." in k}
                or any(tensors[k].tensor_type not in allowed for k in expected)):
            raise ValueError("Expected a complete Nano IQ2 or MXFP4 expert set")
    for layer in ([decode_layers] if mtp else range(decode_layers if full else 4)):
        prefix = f"blk.{layer}."
        routed = []
        planes = ("up", "down") if nano else ("gate", "up", "down")
        width = params["moe_latent_size"] if nano else embd
        for plane in (() if nano and layer not in banks else planes):
            t = tensors[prefix + f"ffn_{plane}_exps.weight"]
            shape = (ffn_exp, width) if plane == "down" else (width, ffn_exp)
            if tensor_shape(t) != (*shape, n_exp) or t.tensor_type not in allowed:
                raise ValueError(f"Unexpected expert tensor {t.name}: {t.shape} {t.tensor_type.name}")
            routed.append(part(t, n_exp))
        if routed:
            if sum(data.shape[1] for _, data in routed) % 4096:
                raise ValueError(f"Unaligned expert stride at block {layer}")
            slab(f"bank{layer}", routed)
        dense.extend(part(t) for k, t in tensors.items()
                     if k.startswith(prefix) and "_exps.weight" not in k)
    if full:
        if has_ple:
            for field in ("norm", "down", "up"):
                dense.append(part(tensors[f"output_hc_{field}.weight"]))
        else:
            dense.append(part(tensors["output_norm.weight"]))
            if nano:
                dense.append(part(tensors["hc_head_read.weight"]))
        emb = tensors["token_embd.weight"]
        if tensor_shape(emb) != (embd, vocab) or (nano and emb.tensor_type.name != ("Q8_0" if mx else "Q4_K")):
            raise ValueError("Unexpected token embeddings")
        if nano or emb.tensor_type.name == "BF16":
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


def _as_f32_array(tensor):
    import numpy as np

    ttype = int(tensor.tensor_type)
    raw = np.asarray(tensor.data)
    if ttype == 0:  # F32
        return raw.view("<f4").astype(np.float32, copy=False)
    if ttype == 1:  # F16
        return raw.view("<f2").astype(np.float32)
    if ttype == 30:  # BF16
        u32 = raw.view("<u2").astype(np.uint32) << 16
        return u32.view("<f4")
    raise ValueError(f"Unsupported vision tensor type {ttype} for {tensor.name}")


def _to_f16_bytes(tensor):
    import numpy as np

    arr = _as_f32_array(tensor)
    return arr.astype("<f2").tobytes()


def vision_pack(reader, directory, verify_only=False):
    """Pack a Qwen3-VL / Qwen3.5 / Qwen4 mmproj GGUF into vision.slab + vision.tsv."""
    import numpy as np

    def field(key, default=None):
        return reader.fields[key].contents() if key in reader.fields else default

    arch = field("general.architecture")
    if arch != "clip":
        raise ValueError(f"Expected clip mmproj architecture, got {arch!r}")
    proj_type = field("clip.vision.projector_type") or field("clip.projector_type")
    if proj_type not in ("qwen3vl_merger", "qwen2.5vl_merger", "qwen2vl_merger"):
        raise ValueError(f"Unsupported vision projector_type {proj_type!r}")

    n_layers = int(field("clip.vision.block_count"))
    hidden = int(field("clip.vision.embedding_length"))
    ffn_dim = int(field("clip.vision.feed_forward_length"))
    n_heads = int(field("clip.vision.attention.head_count"))
    head_dim = int(field("clip.vision.attention.head_dim", hidden // n_heads))
    patch_size = int(field("clip.vision.patch_size", 16))
    merge_size = int(field("clip.vision.spatial_merge_size", 2))
    proj_dim = int(field("clip.vision.projection_dim"))
    eps = float(field("clip.vision.attention.layer_norm_epsilon", 1e-6))
    image_mean = [float(x) for x in field("clip.vision.image_mean", [0.5, 0.5, 0.5])]
    image_std = [float(x) for x in field("clip.vision.image_std", [0.5, 0.5, 0.5])]
    min_pixels = int(field("clip.vision.image_min_pixels", 65536))
    max_pixels = int(field("clip.vision.image_max_pixels", 16777216))
    if merge_size != 2 or head_dim * n_heads != hidden:
        raise ValueError(f"Unsupported vision geometry: hidden={hidden} heads={n_heads} head_dim={head_dim} merge={merge_size}")

    tensors = {t.name: t for t in reader.tensors}
    entries = []
    offset = 0
    slab_path = directory / "vision.slab"
    chunks = []

    def add_raw(name, payload, rows, stride, qtype):
        nonlocal offset
        pad = (-offset) & 4095
        if pad:
            chunks.append(bytes(pad))
            offset += pad
        digest = hashlib.sha256(payload).hexdigest()
        line = f"{name} vision {offset} {len(payload)} {rows} {stride} {digest} {qtype}"
        entries.append(line)
        chunks.append(payload)
        offset += len(payload)

    def add_f32(name, tensor):
        arr = np.ascontiguousarray(_as_f32_array(tensor), dtype="<f4")
        rows = int(arr.shape[0]) if arr.ndim > 1 else 1
        stride = arr.nbytes // rows
        add_raw(name, arr.tobytes(), rows, stride, 0)

    def add_weight(name, tensor):
        # Store 2D linear weights in F16 (type 1) or preserve native Q8_0 (type 8).
        ttype = int(tensor.tensor_type)
        dims = tensor_shape(tensor)
        rows = int(dims[-1]) if len(dims) > 1 else 1
        if ttype == 8:  # Q8_0
            raw = bytes(tensor.data)
            add_raw(name, raw, rows, len(raw) // rows, 8)
        else:
            raw = _to_f16_bytes(tensor)
            add_raw(name, raw, rows, len(raw) // rows, 1)

    # Pre-sum still-image temporal patch kernels: W_still = patch_embd_0 + patch_embd_1.
    p0 = _as_f32_array(tensors["v.patch_embd.weight"])
    if "v.patch_embd.weight.1" in tensors:
        p1 = _as_f32_array(tensors["v.patch_embd.weight.1"])
        p_still = np.ascontiguousarray(p0 + p1, dtype="<f4")
    else:
        p_still = np.ascontiguousarray(p0, dtype="<f4")
    patch_rows = int(p_still.shape[-1]) if p_still.ndim >= 2 else hidden
    # Pack patch kernel as [out_dim, in_dim] F32 for single-pass patch projection.
    p_flat = p_still.reshape(hidden, -1) if p_still.size == hidden * 3 * patch_size * patch_size else p_still.reshape(patch_rows, -1)
    add_raw("v.patch_embd_still.weight", np.ascontiguousarray(p_flat, dtype="<f4").tobytes(),
            int(p_flat.shape[0]), int(p_flat.shape[1]) * 4, 0)
    add_f32("v.patch_embd.bias", tensors["v.patch_embd.bias"])
    add_f32("v.position_embd.weight", tensors["v.position_embd.weight"])
    if "v.pre_ln.weight" in tensors:
        add_f32("v.pre_ln.weight", tensors["v.pre_ln.weight"])
        add_f32("v.pre_ln.bias", tensors["v.pre_ln.bias"])

    deepstack_layers = []
    for l in range(n_layers):
        p = f"v.blk.{l}."
        add_f32(p + "ln1.weight", tensors[p + "ln1.weight"])
        add_f32(p + "ln1.bias", tensors[p + "ln1.bias"])
        add_weight(p + "attn_qkv.weight", tensors[p + "attn_qkv.weight"])
        add_f32(p + "attn_qkv.bias", tensors[p + "attn_qkv.bias"])
        add_weight(p + "attn_out.weight", tensors[p + "attn_out.weight"])
        add_f32(p + "attn_out.bias", tensors[p + "attn_out.bias"])
        add_f32(p + "ln2.weight", tensors[p + "ln2.weight"])
        add_f32(p + "ln2.bias", tensors[p + "ln2.bias"])
        add_weight(p + "ffn_up.weight", tensors[p + "ffn_up.weight"])
        add_f32(p + "ffn_up.bias", tensors[p + "ffn_up.bias"])
        add_weight(p + "ffn_down.weight", tensors[p + "ffn_down.weight"])
        add_f32(p + "ffn_down.bias", tensors[p + "ffn_down.bias"])
        ds = f"v.deepstack.{l}."
        if ds + "norm.weight" in tensors:
            deepstack_layers.append(l)
            add_f32(ds + "norm.weight", tensors[ds + "norm.weight"])
            add_f32(ds + "norm.bias", tensors[ds + "norm.bias"])
            add_weight(ds + "fc1.weight", tensors[ds + "fc1.weight"])
            add_f32(ds + "fc1.bias", tensors[ds + "fc1.bias"])
            add_weight(ds + "fc2.weight", tensors[ds + "fc2.weight"])
            add_f32(ds + "fc2.bias", tensors[ds + "fc2.bias"])

    if "v.post_ln.weight" in tensors:
        add_f32("v.post_ln.weight", tensors["v.post_ln.weight"])
        add_f32("v.post_ln.bias", tensors["v.post_ln.bias"])
    add_weight("mm.0.weight", tensors["mm.0.weight"])
    add_f32("mm.0.bias", tensors["mm.0.bias"])
    add_weight("mm.2.weight", tensors["mm.2.weight"])
    add_f32("mm.2.bias", tensors["mm.2.bias"])

    pos_embd_rows = int(_as_f32_array(tensors["v.position_embd.weight"]).size // hidden)
    vision_params = {
        "projector_type": proj_type,
        "block_count": n_layers,
        "embedding_length": hidden,
        "feed_forward_length": ffn_dim,
        "attention.head_count": n_heads,
        "attention.head_dim": head_dim,
        "patch_size": patch_size,
        "spatial_merge_size": merge_size,
        "projection_dim": proj_dim,
        "layer_norm_epsilon": eps,
        "image_mean": image_mean,
        "image_std": image_std,
        "image_min_pixels": min_pixels,
        "image_max_pixels": max_pixels,
        "position_embd_count": pos_embd_rows,
        "deepstack_layers": deepstack_layers,
    }

    tsv_content = "\n".join(entries) + "\n"
    tsv_path = directory / "vision.tsv"
    if verify_only:
        if not slab_path.is_file() or not tsv_path.is_file():
            raise ValueError("Missing vision.slab or vision.tsv")
        if tsv_path.read_text(encoding="utf-8") != tsv_content:
            raise ValueError("vision.tsv differs")
        actual = slab_path.read_bytes()
        expected = b"".join(chunks)
        if actual != expected:
            raise ValueError("vision.slab differs")
        return vision_params

    with slab_path.open("wb") as dst:
        for chunk in chunks:
            dst.write(chunk)
    tsv_path.write_text(tsv_content, encoding="utf-8")

    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["vision_index"] = "vision.tsv"
        manifest["vision_params"] = vision_params
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                 encoding="utf-8")
    return vision_params


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Packing requires gguf and numpy. Without a mode, only the layer 0 and 37 probe files are packed.")
    parser.add_argument("gguf", type=Path, help="Input model GGUF")
    parser.add_argument("directory", type=Path, help="Output bundle directory")
    parser.add_argument("--verify-only", action="store_true", help="Check an existing pack")
    parser.add_argument("--second-shard", type=Path, help="Second of two Nano UD-Q4_K_XL GGUF shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--meta-only", action="store_true", help="Export only manifest and tokenizer")
    mode.add_argument("--mtp-only", action="store_true", help="Pack only the Block 40 sidecar")
    mode.add_argument("--mmproj-only", action="store_true", help="Pack a Qwen3-VL/3.5/4 mmproj GGUF into vision.slab")
    mode.add_argument("--slice-lookup", type=Path, help="Pack layers 0–3, lookup and projection")
    mode.add_argument("--full", action="store_true", help="Pack all decode layers and head (no PLE lookup)")
    mode.add_argument("--full-lookup", type=Path, metavar="LOOKUP", help="Pack all decode layers with the n-gram lookup GGUF")
    mode.add_argument("--reuse-lookup", type=Path, help="Pack all 40 decode layers and symlink an existing lookup.slab")
    args = parser.parse_args()
    for path in (args.gguf, args.slice_lookup, args.full_lookup, args.reuse_lookup, args.second_shard):
        if path and not path.is_file():
            parser.error(f"Input file not found: {path}")
    if args.verify_only and not args.directory.is_dir():
        parser.error(f"Bundle directory not found: {args.directory}")
    return args


def merge_nano_shards(reader, second):
    shards = (reader, second)
    for i, shard in enumerate(shards):
        expected = {"split.count": 2, "split.no": i, "split.tensors.count": 1048}
        if any(k not in shard.fields or shard.fields[k].contents() != value for k, value in expected.items()):
            raise ValueError("Invalid Nano split metadata or shard order")
    tensors = [t for shard in shards for t in shard.tensors]
    if len(tensors) != 1048 or len({t.name for t in tensors}) != 1048:
        raise ValueError("Incomplete or duplicate Nano shard tensors")
    reader.tensors.extend(second.tensors)


def main(args):
    import gguf

    reader = gguf.GGUFReader(args.gguf)
    arch = reader.fields["general.architecture"].contents()
    if args.mmproj_only:
        args.directory.mkdir(parents=True, exist_ok=True)
        vision_pack(reader, args.directory, args.verify_only)
        return
    if args.second_shard:
        if arch != "nemochonk" or not args.full or any(p.suffix != ".gguf" for p in (args.gguf, args.second_shard)):
            raise ValueError("Two shards require --full and two Nano GGUFs")
        merge_nano_shards(reader, gguf.GGUFReader(args.second_shard))
    elif arch == "nemochonk" and args.full and "split.count" in reader.fields and reader.fields["split.count"].contents() > 1:
        raise ValueError("Split Nano GGUF requires --second-shard")
    if arch not in ("qwen4exp", "qwen35moe", "nemochonk"):
        raise ValueError(f"Unsupported architecture {arch!r}")
    if arch == "nemochonk" and not (args.full or args.meta_only or args.mtp_only):
        raise ValueError("Use --full for the NemoChonk Nano trunk")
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
        if is_full and (not args.verify_only or arch == "nemochonk"):
            export_metadata(reader, args.gguf, args.directory, args.verify_only)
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
