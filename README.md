# rdna-infer

Bare-metal C++20 Vulkan inference engine for running large Mixture-of-Experts coding models (35B to 122B) at long context (16K to 256K) on a single 16 GB AMD GPU.

**Give your coding agent this prompt**

> Set up https://github.com/AccursedGalaxy/rdna-infer on this machine. Follow [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md), check my hardware, build and run the CPU tests. Ask before installing packages or downloading weights. If the GPU is compatible, help me run a short guarded prompt.

You can build and run the offline tests on Linux without a GPU. Inference requires AMD Mesa RADV. The RX 6800 XT is the verified card. See [Issue #1](https://github.com/AccursedGalaxy/rdna-infer/issues/1) for other GPUs.

## Benchmarks

[![Median decode on one RX 6800 XT, in tokens per second. Swift 35B reached 102.3 with rdna-infer and 33.6 with llama.cpp. Qwen3.5 122B reached 24.1 and 12.1 respectively.](docs/decode-speed.png)](docs/BENCHMARKS.md)

Each pair used the same weights and task. The chart shows [median decode speed across all turns](docs/BENCHMARKS.md#reading-the-chart). The 35B task was an OpenCode bug fix. The 122B task was a three-turn coding chat with `--no-spec` on rdna-infer and a 6,144 MiB MoE cache on llama.cpp.

All results come from one RX 6800 XT (`gfx1030`, 16,368 MiB VRAM, PCIe 4.0 x16) with a Ryzen 7 5800X, 32 GiB DDR4, NVMe SSD and Mesa 26.2.5-arch1.1 (1,000 MHz MCLK). The system used the stock 15.62 GiB GTT cap and kept at least 2,048 MiB of VRAM free.

| Model & Workload | Decode | Code-Edit Decode | Prefill | `llama.cpp` Baseline | Min Free VRAM |
| --- | ---: | ---: | ---: | --- | ---: |
| `Qwen3.5-122B` (`IQ2_XXS`, 4.4K 3-turn) | **22.6–25.1 tok/s** | **30.4 tok/s** | 169 tok/s | 11.4–12.7 tok/s (**1.82x** total) | 2,359 MiB |
| `Qwen3.5-122B` (`IQ2_XXS`, 122K ctx) | **16.3–17.7 tok/s** | — | 139 tok/s | — | 2,426 MiB |
| `Swift-35B` (`IQ3_XXS`, OpenCode 262K limit) | **98.6–103.6 tok/s** | — | 10.7K in 8.26 s | 32.9–33.9 tok/s (**3.0×** median decode) | 2,690 MiB |
| `Swift-35B` (`IQ4_XS`, OpenCode 262K limit) | **77.6–86.9 tok/s** | **170.5 tok/s** | 10.7K in 12.2 s | 32.9–33.9 tok/s (`IQ3_XXS`, **1.89x** wall) | 2,686 MiB |
| `Swift-35B` (`IQ3_XXS`, 16K / 128K) | **97–101** / **91–94 tok/s** | — | 1,330 tok/s | 29.4 tok/s at 16K (**~3.3x** decode) | 2,227 MiB |
| `Ornith-1.5-35B` (`Q4_K_M`, 4K / edit) | **95–98 tok/s** | **130.4 tok/s** | 1,287 tok/s | — | 2,226 MiB |

- **Agentic coding (Terminal-Bench 2.1, 5 uncapped tasks, OpenCode 2.5.1):** 4-bit `Swift-35B (IQ4_XS)` solved **4/5** tasks (14/21 checks) in **3.4 min** avg (85.5 tok/s weighted, 120.7 peak). `Qwen3.5-122B (IQ2_XXS)` solved **3/5** tasks with the highest check count (**17/21**) in **15.3 min** avg (22.4 tok/s). `Ornith-1.5-35B (Q4_K_M)` solved **3/5** tasks (16/21 checks) in **4.3 min** avg.
- **Verification:** Every kernel and model path passed `VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`), Mesa RADV ACO checks (`0` spilled SGPRs/VGPRs, `0` scratch bytes), and bit-exact greedy parity against pinned references.
- Full methodology, per-turn breakdowns, thermals, and all 6 benchmark tables live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Supported models & formats

- **Architectures:** `qwen4exp` (30 GDN + 10 sparse QSA layers with n-gram lookup, e.g. `Swift-Qwen4-35B-A3B`) and `qwen35moe` (3 GDN + 1 dense gated GQA repeating, e.g. `Ornith-1.5-35B`, `Qwen3.5-122B-A10B`).
- **Routed expert quants:** `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q6_K`.
- **Interfaces:** Standalone CLI (`rdna-infer run`), OpenAI-compatible HTTP/SSE server (`rdna-infer serve`) with tool calling and `<think>` reasoning separation, and an OpenCode launcher (`scripts/opencode_rdna.py`).

## Quick start

### 1. Build and run offline tests

Use a full Git clone for the benchmark tests. You need Linux, CMake 3.20+, a C++20 compiler, Make or Ninja, Vulkan headers and loader, `liburing` development files, `glslc`, `spirv-val` and Python 3. See the [setup guide](docs/AGENT_SETUP.md) for shader tool versions and driver checks.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer test_phase4_cpu -j 2
./build/test_phase4_cpu
python3 -m unittest discover -s tests -p "test_*.py"
python3 tools/pack_slab.py --help
```

### 2. Pack a GGUF bundle once

Check [GPU compatibility](docs/AGENT_SETUP.md#check-the-gpu-before-packing) before packing. Install `gguf` and `numpy` in a Python virtual environment. Set `MODEL` to the GGUF path and `BUNDLE` to a new directory. Choose one command.

```sh
# qwen35moe (Qwen3.5-122B, Ornith 35B, etc.)
python3 tools/pack_slab.py "$MODEL" "$BUNDLE" --full

# qwen4exp (Swift 35B with external n-gram lookup)
python3 tools/pack_slab.py "$MODEL" "$BUNDLE" --full-lookup "$LOOKUP"
```

If you already have a packed bundle, set `BUNDLE` to that directory. Use `--meta-only` to refresh just the manifest and tokenizer.

### 3. Run from the CLI

Run GPU binaries through `scripts/safe_gpu_run.sh`. The guard requires CPU Tctl and GPU junction sensors and at least 2,048 MiB free VRAM. Install the Khronos validation layer for this first check. Use `-i` for an interactive session and `--raw` to skip the chat template.

```sh
./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- \
  ./build/rdna-infer run "$BUNDLE" --ctx 4096 --chunk 512 --vram-reserve-mb 2500 \
  -p "Write a C function that returns the larger of two integers." \
  --max-tokens 64 --no-think --stats --validate
```

### 4. Serve an OpenAI-compatible API

`rdna-infer serve` exposes `/v1/chat/completions` (streaming SSE and JSON), `/v1/models`, and `/health`. Defaults match Swift's sampling metadata (`temperature=1.0`, `top_p=0.95`, `top_k=20`), with OpenAI penalty controls, a repetition-only `<think>` loop-breaker (`--no-think-loop-breaker` to disable), automatic cache sizing, and host-RAM prefix caching across turns. Non-loopback `--host` bindings require `--api-key`. Leave `--validate` off for normal speed.

```sh
./scripts/safe_gpu_run.sh --timeout 14400 --max-junction 95 --cooldown 3 -- \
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
- **Zero-D2H 3-tier cache (`src/tiered_cache.hpp`, `src/io_uring_reader.hpp`):** Models that fit in GTT stream directly over PCIe; larger models use an exclusive `VRAM L1 (SLRU) -> RAM/GTT L2 (AVX2 CopyPool) -> NVMe L3 (io_uring)` hierarchy with zero device-to-host evictions (`d2h=0`).
- **Dual-horizon prefetch (`src/route_prefetch.hpp`):** Runs a side-effect-free router pass on the current residual to prefetch `L+1` experts over PCIe (~80% recall) and `L+2` experts from NVMe (~72% recall) ahead of execution.
- **Adaptive-K n-gram self-speculation (`src/ngram_draft.hpp`, `src/spec_decode.hpp`):** Enabled by default (`--spec-max-k 8`, disable with `--no-spec`). Drafts from prompt and history suffixes with zero extra weights, verifies batches in one pass, and rolls back GDN state without extra forward passes. Greedy output is byte-identical to `--no-spec`.
- **Host-resident KV & ACO-verified shaders (`shaders/`):** Keeps KV history in host RAM, borrows expanded-KV VRAM as extra expert cache during 122B long-context prefill, and compiles every GLSL kernel to SPIR-V checked against Mesa RADV ACO disassembly.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical deep-dive and dataflow diagram.

## Roadmap

1. **More model architectures:** Add popular open-weight MoE families beyond `qwen4exp` and `qwen35moe`.
2. **Broader GPU support (community-tested):** Verify RDNA3 and RDNA4 hosts and add a Wave32 fallback in `qsa.comp` for NVIDIA and Intel Vulkan drivers as testers with those GPUs come online.

## Documentation

- [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md) — agent-assisted setup runbook for Linux + AMD RADV hosts
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — technical deep-dive (3-tier cache, dual-horizon prefetch, self-speculation, shaders)
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — full benchmark tables, methodology, and Terminal-Bench 2.1 breakdown
- [docs/daily-coding.md](docs/daily-coding.md) — 122B daily coding notes, GPU ownership rules, and competitor limits
- [docs/FRONTIER_122B_PLAN.md](docs/FRONTIER_122B_PLAN.md) — original 122B 3-tier design plan (Phases A–E implemented on `main`)
- [docs/repo-bench.md](docs/repo-bench.md) — repository patch pilot harness
- [STATUS.md](STATUS.md) — current state, roadmap, and milestone ledger

## License

MIT. See [LICENSE](LICENSE).
