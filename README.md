# rdna-infer

**One 16 GB RX 6800 XT and 32 GB of system RAM** ran Mistral 5 Nano (`NemoChonk-Nano-95B`, 53.4 GB `UD-Q4_K_XL` MXFP4) at **41.7 to 43.7 tokens/s** warm decode (up to **2.89x** vs `llama.cpp`), `NemoChonk-Nano-95B` (`UD-IQ2_XXS`) at **59.7 to 75.1 tokens/s**, Qwen3.5-122B (`IQ2_XXS`) at **24.1 tokens/s**, and Swift-35B (`IQ3_XXS`) at **102.3 tokens/s**. Pure Vulkan on Mesa RADV, with no ROCm or kernel boot tweaks.

For models larger than host RAM, a three-tier VRAM/RAM/NVMe cache uses segmented LRU (SLRU) in VRAM, async `io_uring` streaming and zero GPU-to-host eviction traffic (`d2h=0`). On NemoChonk Nano, pre-attention shortcut routing transfers exact experts over PCIe while the mixer computes, paired with native MXFP4 kernels and the model's optional Block 40 MTP draft head.

[![Vulkan decode speed on one RX 6800 XT, in tokens per second. NemoChonk Nano 95B UD-Q4_K_XL reached 43.7 with rdna-infer and 17.3 with llama.cpp. NemoChonk Nano 95B UD-IQ2_XXS reached 75.1 and 47.6. Swift 35B reached 102.3 and 33.6. Qwen3.5 122B reached 24.1 and 12.1.](docs/decode-speed.png)](docs/BENCHMARKS.md)

| Hardware | Memory | Status |
| --- | --- | --- |
| RX 6800 XT (RDNA 2) | 16 GB VRAM + 32 GB RAM + NVMe | Verified on one Linux machine |
| Other RDNA 2, RDNA 3 and RDNA 4 cards | Minimums unknown | Unverified · [Testers wanted in issue #1](https://github.com/AccursedGalaxy/rdna-infer/issues/1) |

The [122B coding chat](benchmarks/receipts/qwen35-122b-chat.json) started with 4,407 tokens in a 16K context. The [Swift OpenCode bug fix](benchmarks/receipts/swift-opencode.json) used a 262K limit. Each bar is a median across turns. See [benchmark methods](docs/BENCHMARKS.md#reading-the-chart), [receipt coverage](benchmarks/README.md) and [how the cache works](docs/ARCHITECTURE.md).

**Give your coding agent this prompt**

> Set up https://github.com/AccursedGalaxy/rdna-infer on this machine. Follow [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md), check my hardware, build and run the CPU tests. Ask before installing packages or downloading weights. If the GPU is compatible, help me run a short prompt.

You can build and run the offline tests on Linux without a GPU. Inference requires AMD Mesa RADV.

## Benchmarks

All results come from one RX 6800 XT (`gfx1030`, 16,368 MiB VRAM, PCIe 4.0 x16) with a Ryzen 7 5800X, 32 GiB DDR4, NVMe SSD and Mesa 26.2.5-arch1.1 (1,000 MHz MCLK). The system used the stock 15.62 GiB GTT cap and kept at least 2,048 MiB of VRAM free.

| Model & workload | Decode (tokens/s) | Prompt processing | `llama.cpp` decode | Min free VRAM | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| NemoChonk Nano 95B `UD-Q4_K_XL` (53.4 GB MXFP4), 4K/16K warm | **41.7–43.7** | 132–149 tokens/s | 15.1–17.3 | 2,374 MiB | [Benchmarks](docs/BENCHMARKS.md#nemochonk-nano-95b-ud-q4_k_xl-and-ud-iq2_xxs-vs-llamacpp) |
| NemoChonk Nano 95B `UD-IQ2_XXS` (26.8 GB, 0 NVMe), 4K/16K warm | **59.7–75.1** | 220–224 tokens/s | 46.5–47.6 | 2,201 MiB | [Benchmarks](docs/BENCHMARKS.md#nemochonk-nano-95b-ud-q4_k_xl-and-ud-iq2_xxs-vs-llamacpp) |
| Qwen3.5-122B `IQ2_XXS`, three turns, speculation off | **22.6–25.1** | 26.02 s to first token | 11.4–12.7 | 2,359 MiB | [JSON](benchmarks/receipts/qwen35-122b-chat.json) |
| Qwen3.5-122B `IQ2_XXS`, 122K | **16.3–17.7** | 139 tokens/s | — | 2,426 MiB | [JSON](benchmarks/receipts/qwen35-122b-122k.json) |
| Swift-35B `IQ3_XXS`, OpenCode | **98.6–103.6** | 10.7K file read, 8.26 s to first token | 32.9–33.9 | 2,690 MiB | [JSON](benchmarks/receipts/swift-opencode.json) |
| Swift-35B `IQ4_XS`, OpenCode | **77.6–86.9** | 10.7K file read, 12.20 s to first token | — | 2,686 MiB | [JSON](benchmarks/receipts/swift-opencode.json) |
| Swift-35B `IQ3_XXS`, 16K / 128K warm probes | **97.6 / 90.8–90.9** | 1,330 tokens/s at 16K | 29.4 at 16K | 2,227 MiB | [JSON](benchmarks/receipts/swift-probes.json) |
| Ornith-1.5-35B `Q4_K_M`, 4K | **95.0** | 1,287 tokens/s | — | 2,226 MiB | [Historical only](benchmarks/README.md#missing-runs) |

See the [three-turn code-edit results](docs/BENCHMARKS.md#3-adaptive-k-n-gram-self-speculation-on-code-edits-3-turn-refactor-temp0) separately. Their raw logs are incomplete.

- **[Terminal-Bench 2.1](benchmarks/receipts/terminal-bench.json)** (five tasks, OpenCode 2.5.1) — 4-bit `Swift-35B (IQ4_XS)` solved **4/5** tasks (14/21 checks) in **3.4 min** avg (85.5 tok/s weighted, 120.7 peak). `Qwen3.5-122B (IQ2_XXS)` solved **3/5** tasks with the highest check count (**17/21**) in **15.3 min** avg (22.4 tok/s). `Ornith-1.5-35B (Q4_K_M)` solved **3/5** tasks (16/21 checks) in **4.3 min** avg.
- **Verification:** Every kernel and model path passed `VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`), Mesa RADV ACO checks (`0` spilled SGPRs/VGPRs, `0` scratch bytes), and bit-exact greedy parity against pinned references.
- Full methodology, per-turn breakdowns, thermals, and all 6 benchmark tables live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Supported models & formats

- **Architectures:** `nemochonk` (`NemoChonk-Nano-95B-A7B-Preview`, 32 Gated DeltaProduct + 8 sparse 1-KV-head attention + 28 shortcut MoE banks, optional Block 40 MTP draft sidecar), `qwen4exp` (30 GDN + 10 sparse QSA layers with n-gram lookup, e.g. `Swift-Qwen4-35B-A3B`) and `qwen35moe` (3 GDN + 1 dense gated GQA repeating, e.g. `Ornith-1.5-35B`, `Qwen3.5-122B-A10B`).
- **Native vision (`qwen4exp` & `qwen35moe`):** Packs `qwen3vl_merger` `mmproj` GGUFs into `vision.slab` (`--mmproj-only`). Weights stay in `HOST_CACHED` GTT (0 MiB permanent VRAM cost) and stream per-layer into transient VRAM during encoding using `dot2` GEMM and FlashAttention-2 shaders (`302 ms` at `640×480` / 300 tokens, `1,185 ms` at `1184×896` / 1,036 tokens on RX 6800 XT, `val_errors=0`, `0` ACO spills). Multi-turn API chats cache visual embeddings and KV prefixes (`0 ms` ViT on follow-up turns).
- **Routed expert quants:** `IQ1_S`, `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q6_K`, `MXFP4`.
- **Interfaces:** Standalone CLI (`rdna-infer run`, including `--image FILE` and `--image-detail low|auto|high`), OpenAI-compatible HTTP/SSE server (`rdna-infer serve`) with `image_url` base64 vision inputs, tool calling, and `<think>` reasoning separation, and an OpenCode launcher (`scripts/opencode_rdna.py`).

## Quick start

### 1a. Install the Linux x86_64 build

Download `rdna-infer-linux-x86_64.tar.gz` and `SHA256SUMS` from the [latest release](https://github.com/AccursedGalaxy/rdna-infer/releases/latest) (v0.2.0+).

Use an empty directory on an AVX2-capable Linux host. The release targets Ubuntu 24.04 or newer and current Arch and Fedora. It needs the Vulkan loader, a recent Mesa RADV driver, liburing 2, glibc and the standard C++ runtime. The compiled SPIR-V files ship beside the executable. Keep them together when moving the directory.

```sh
base=https://github.com/AccursedGalaxy/rdna-infer/releases/latest/download && curl -fsSL "$base/rdna-infer-linux-x86_64.tar.gz" -o rdna-infer-linux-x86_64.tar.gz && curl -fsSL "$base/SHA256SUMS" -o SHA256SUMS && sha256sum -c SHA256SUMS && tar -xzf rdna-infer-linux-x86_64.tar.gz && cd rdna-infer-linux-x86_64
```

With a compatible packed model, set `BUNDLE` to its directory. [Check the GPU](docs/AGENT_SETUP.md#check-the-gpu-before-packing) first and install the Khronos validation layer for this check. For a GGUF, go to step 2.

```sh
./build/rdna-infer run "$BUNDLE" --ctx 4096 --chunk 512 --vram-reserve-mb 2500 \
  -p "Write a C function that returns the larger of two integers." --max-tokens 64 --no-think --stats --validate
```

### 1b. Build from source instead

Use a full Git clone for the benchmark tests. You need Linux, CMake 3.20+, a C++20 compiler, Make or Ninja, Vulkan headers and loader, `liburing`, `libpng`, and `libjpeg` development files (plus optional `libwebp`), `glslc`, `spirv-val` and Python 3. See the [setup guide](docs/AGENT_SETUP.md) for shader tool versions and driver checks.

```sh
git clone https://github.com/AccursedGalaxy/rdna-infer.git
cd rdna-infer
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer test_phase4_cpu -j 2
./build/test_phase4_cpu
python3 -m unittest discover -s tests -p "test_*.py"
python3 tools/pack_slab.py --help
```

### 2. Pack a GGUF bundle once

Check [GPU compatibility](docs/AGENT_SETUP.md#check-the-gpu-before-packing) before packing. Install `gguf` and `numpy` in a Python virtual environment. Set `MODEL` to the GGUF path and `BUNDLE` to a new directory. Choose one command.

```sh
# nemochonk (NemoChonk-Nano-95B UD-IQ2_XXS, single GGUF)
python3 tools/pack_slab.py "$MODEL" "$BUNDLE" --full

# nemochonk (NemoChonk-Nano-95B UD-Q4_K_XL, two-shard GGUF + optional MTP sidecar)
python3 tools/pack_slab.py "$SHARD1" "$BUNDLE" --full --second-shard "$SHARD2"
python3 tools/pack_slab.py "$MTP_GGUF" "$BUNDLE" --mtp-only

# qwen35moe (Qwen3.5-122B, Ornith 35B, etc.)
python3 tools/pack_slab.py "$MODEL" "$BUNDLE" --full

# qwen4exp (Swift 35B with external n-gram lookup)
python3 tools/pack_slab.py "$MODEL" "$BUNDLE" --full-lookup "$LOOKUP"

# Optional native vision sidecar (qwen4exp / qwen35moe mmproj GGUF)
python3 tools/pack_slab.py "$MMPROJ" "$BUNDLE" --mmproj-only
```

If you already have a packed bundle, set `BUNDLE` to that directory. Use `--meta-only` to refresh just the manifest and tokenizer.

### 3. Run from the CLI

Install the Khronos validation layer for your first check. Use `-i` for an interactive session and `--raw` to skip the chat template. For long or unattended runs on AMD CPU + AMD GPU Linux hosts, you can optionally wrap commands with `scripts/safe_gpu_run.sh` to enforce timeout, temperature and VRAM reserve limits.

```sh
./build/rdna-infer run "$BUNDLE" --ctx 4096 --chunk 512 --vram-reserve-mb 2500 \
  -p "Write a C function that returns the larger of two integers." \
  --max-tokens 64 --no-think --stats --validate
```

### 4. Serve an OpenAI-compatible API

`rdna-infer serve` exposes `/v1/chat/completions` (streaming SSE and JSON), `/v1/models`, and `/health`. Defaults match Swift's sampling metadata (`temperature=1.0`, `top_p=0.95`, `top_k=20`), with OpenAI penalty controls, a repetition-only `<think>` loop-breaker (`--no-think-loop-breaker` to disable), automatic cache sizing, and host-RAM prefix caching across turns. Non-loopback `--host` bindings require `--api-key`. Leave `--validate` off for normal speed.

```sh
./build/rdna-infer serve "$BUNDLE" --host 127.0.0.1 --port 8080 \
  --ctx 4096 --vram-reserve-mb 2500 --chunk 512 --reasoning-effort low
```

### 5. Use with OpenCode

Stop any existing server first. The launcher starts its own guarded server and keeps it warm for 15 minutes after the last client exits. It looks for `opencode` on your PATH or uses `OPENCODE_BIN`. Start with the 128K preset only if your model and memory budget allow it. The default preset uses 262K.

```sh
python3 scripts/opencode_rdna.py --model-dir "$BUNDLE" --fast --max-junction 95 --dry-run
python3 scripts/opencode_rdna.py --model-dir "$BUNDLE" --fast --max-junction 95
python3 scripts/opencode_rdna.py --stop-daemon
```

Use `--effort high` for more reasoning or `--no-daemon` to release VRAM on exit. The server keeps up to three recent system prefixes in host RAM within `--prefix-cache-mb` (2,048 MiB by default).

## How it works

The engine uses the Vulkan C API directly. It needs no `ggml`, runtime GGUF loader, ROCm stack or kernel boot tweaks.

- **Offline packed slabs (`tools/pack_slab.py`):** Converts GGUF tensors into 4 KiB-aligned, Wave32-coalesced dense and per-layer expert slabs so startup skips GGUF parsing and repacking.
- **Zero-D2H 3-tier cache (`src/tiered_cache.hpp`, `src/io_uring_reader.hpp`):** Models that fit in GTT stream directly over PCIe; larger models use a `VRAM L1 (SLRU) -> RAM/GTT L2 (AVX2 CopyPool) -> NVMe L3 (io_uring)` hierarchy with zero device-to-host evictions (`d2h=0`).
- **Dual-horizon prefetch (`src/route_prefetch.hpp`):** Runs a side-effect-free router pass on the current residual to prefetch `L+1` experts over PCIe (~80% recall) and `L+2` experts from NVMe (~72% recall) ahead of execution.
- **Adaptive-K n-gram self-speculation (`src/ngram_draft.hpp`, `src/spec_decode.hpp`):** Enabled by default (`--spec-max-k 8`, disable with `--no-spec`). Drafts from prompt and history suffixes with zero extra weights, verifies batches in one pass, and rolls back GDN state without extra forward passes. Greedy output is byte-identical to `--no-spec`.
- **Host-resident KV & ACO-verified shaders (`shaders/`):** Keeps KV history in host RAM, borrows expanded-KV VRAM as extra expert cache during 122B long-context prefill, and compiles every GLSL kernel to SPIR-V checked against Mesa RADV ACO disassembly.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical deep-dive and dataflow diagram.

## Roadmap

1. **More model architectures:** Add popular open-weight MoE families beyond `qwen4exp`, `qwen35moe` and `nemochonk`.
2. **Broader GPU support (community-tested):** Verify RDNA3 and RDNA4 hosts and add a Wave32 fallback in `qsa.comp` for NVIDIA and Intel Vulkan drivers as testers with those GPUs come online.

## Documentation

- [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md) — agent-assisted setup runbook for Linux + AMD RADV hosts
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — technical deep-dive (3-tier cache, dual-horizon prefetch, self-speculation, shaders)
- [docs/VISION_PLAN.md](docs/VISION_PLAN.md) — native Vulkan ViT (`qwen3vl_merger`), 3D M-RoPE, and transient-VRAM streaming design
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — full benchmark tables, methodology, and Terminal-Bench 2.1 breakdown
- [docs/daily-coding.md](docs/daily-coding.md) — 122B daily coding notes, GPU ownership rules, and competitor limits
- [docs/FRONTIER_122B_PLAN.md](docs/FRONTIER_122B_PLAN.md) — original 122B 3-tier design plan (Phases A–E implemented on `main`)
- [docs/repo-bench.md](docs/repo-bench.md) — repository patch pilot harness
- [STATUS.md](STATUS.md) — current state, roadmap, and milestone ledger

## License

MIT. See [LICENSE](LICENSE).
