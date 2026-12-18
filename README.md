# rdna-infer

Bare-metal C++20 Vulkan inference engine for running large Mixture-of-Experts coding models (35B to 122B) at long context (16K to 256K) on a single 16 GB AMD GPU.

It talks to the Vulkan C API directly with no `ggml`, no runtime GGUF loader, and no ROCm stack. Weights are packed once offline into 4 KiB-aligned slabs (`tools/pack_slab.py`). Models that fit in host GTT stream cold experts straight over PCIe; larger models (such as 122B MoEs on 32 GiB RAM) switch automatically to an exclusive 3-tier cache (`VRAM L1 -> RAM/GTT L2 -> NVMe L3` via `io_uring`) with zero kernel boot tweaks. KV history stays in host RAM, and every compute shader is written in GLSL and verified against Mesa RADV ACO disassembly.

## Benchmarks

All numbers below were measured on one desktop machine: AMD Radeon RX 6800 XT (`gfx1030`, 16,368 MiB VRAM, PCIe 4.0 x16), Ryzen 7 5800X, 32 GiB DDR4 (stock Linux 15.62 GiB GTT cap), NVMe SSD, `Mesa 26.2.5-arch1.1` (`1000 MHz` MCLK), keeping `>= 2,048 MiB` free device-wide VRAM at all times. Results are specific to this hardware and should not be extrapolated to untested GPUs.

| Model & Workload | Decode | Code-Edit Decode | Prefill | `llama.cpp` Baseline | Min Free VRAM |
| --- | ---: | ---: | ---: | --- | ---: |
| `Qwen3.5-122B` (`IQ2_XXS`, 4.4K 3-turn) | **22.6–25.1 tok/s** | **30.4 tok/s** | 169 tok/s | 11.4–12.7 tok/s (**1.82x** total) | 2,359 MiB |
| `Qwen3.5-122B` (`IQ2_XXS`, 122K ctx) | **16.3–17.7 tok/s** | — | 139 tok/s | — | 2,426 MiB |
| `Swift-35B` (`IQ4_XS`, OpenCode 262K) | **79–87 tok/s** | **170.5 tok/s** | 10.7K in 12.2 s | 33.3–33.9 tok/s (`IQ3_XXS`, **1.89x** wall) | 2,686 MiB |
| `Swift-35B` (`IQ3_XXS`, 16K / 128K) | **97–104** / **91–94 tok/s** | — | 1,330 tok/s | 29.4–33.9 tok/s (**~3.3x** decode) | 2,227 MiB |
| `Ornith-1.5-35B` (`Q4_K_M`, 4K / edit) | **95–98 tok/s** | **130.4 tok/s** | 1,287 tok/s | — | 2,226 MiB |

- **Agentic coding (Terminal-Bench 2.1, 5 uncapped tasks, OpenCode 2.5.1):** 4-bit `Swift-35B (IQ4_XS)` solved **4/5** tasks (14/21 checks) in **3.4 min** avg (85.5 tok/s weighted, 120.7 peak). `Qwen3.5-122B (IQ2_XXS)` solved **3/5** tasks with the highest check count (**17/21**) in **15.3 min** avg (22.4 tok/s). `Ornith-1.5-35B (Q4_K_M)` solved **3/5** tasks (16/21 checks) in **4.3 min** avg.
- **Verification:** Every kernel and model path passed `VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`), Mesa RADV ACO checks (`0` spilled SGPRs/VGPRs, `0` scratch bytes), and bit-exact greedy parity against pinned references.
- Full methodology, per-turn breakdowns, thermals, and all 6 benchmark tables live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Supported models & formats

- **Architectures:** `qwen4exp` (30 GDN + 10 sparse QSA layers with n-gram lookup, e.g. `Swift-Qwen4-35B-A3B`) and `qwen35moe` (3 GDN + 1 dense gated GQA repeating, e.g. `Ornith-1.5-35B`, `Qwen3.5-122B-A10B`).
- **Routed expert quants:** `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q6_K`.
- **Interfaces:** Standalone CLI (`rdna-infer run`), OpenAI-compatible HTTP/SSE server (`rdna-infer serve`) with tool calling and `<think>` reasoning separation, and an OpenCode launcher (`scripts/opencode_rdna.py`).

## Quick start

> **Fastest setup:** Point your coding agent at [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md) and ask it to check your AMD GPU, install dependencies, build, and smoke-test `rdna-infer` for your host.

### 1. Build and run offline tests

Requires Linux with Mesa RADV (Vulkan 1.3+), CMake 3.20+, a C++20 compiler, Vulkan headers/loader, `liburing` (`liburing-dev` on Debian/Ubuntu), `glslc`, and `spirv-val`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer test_phase4_cpu -j 2
./build/test_phase4_cpu
python3 -m unittest discover -s tests -p "test_*.py"
```

### 2. Pack a GGUF bundle once

`tools/pack_slab.py` (Python 3 + `gguf` + `numpy`) writes aligned weight slabs, `manifest.json`, and `tokenizer.bin`:

```sh
# qwen35moe (Qwen3.5-122B, Ornith 35B, etc.)
python3 tools/pack_slab.py <model.gguf> <model-dir> --full

# qwen4exp (Swift 35B with external n-gram lookup)
python3 tools/pack_slab.py <model.gguf> <model-dir> --full-lookup <ngram-lookup.gguf>
```

If slabs are already packed in `<model-dir>`, pass `--meta-only` to refresh only the manifest and tokenizer.

### 3. Run from the CLI

Run GPU binaries through `scripts/safe_gpu_run.sh` for exclusive GPU locking, thermal stops, and VRAM floor enforcement. Use `-i` for an interactive session and `--raw` to skip the chat template.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- \
  ./build/rdna-infer run <model-dir> -p "Write a C function that returns the larger of two integers." --stats --validate
```

### 4. Serve an OpenAI-compatible API

`rdna-infer serve` exposes `/v1/chat/completions` (streaming SSE and JSON), `/v1/models`, and `/health`. Defaults match Swift's sampling metadata (`temperature=1.0`, `top_p=0.95`, `top_k=20`), with OpenAI penalty controls, a repetition-only `<think>` loop-breaker (`--no-think-loop-breaker` to disable), automatic cache sizing, and host-RAM prefix caching across turns. Non-loopback `--host` bindings require `--api-key`. Leave `--validate` off for normal speed.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  SAFE_GPU_RUN_PROFILE=terminal-bench SAFE_GPU_RUN_MARGIN_C=5 SAFE_GPU_RUN_COMPUTE=1 \
  ./scripts/safe_gpu_run.sh --timeout 14400 --max-junction 105 --cooldown 6 -- \
  ./build/rdna-infer serve <model-dir> --host 127.0.0.1 --port 8080 \
    --ctx 262144 --vram-reserve-mb 2500 --chunk 512 --reasoning-effort low
```

### 5. Use with OpenCode

`scripts/opencode_rdna.py` launches OpenCode against a guarded local server (262K context, up to 64K output tokens, automatic compaction). Use `/models` inside OpenCode to switch between low and high reasoning effort on the same loaded weights.

```sh
# Start OpenCode and keep the server warm after exit (15-minute idle timeout)
python3 scripts/opencode_rdna.py --daemon

# Reconnect from another project, or start a single session
python3 scripts/opencode_rdna.py

# High reasoning effort / 128K fast preset / release VRAM immediately
python3 scripts/opencode_rdna.py --effort high
python3 scripts/opencode_rdna.py --fast
python3 scripts/opencode_rdna.py --stop-daemon
```

The server keeps up to three recent system prefixes in host RAM within `--prefix-cache-mb` (2,048 MiB default). For manual OpenCode setup, point `local/Swift-Low` and `local/Swift-High` at `http://127.0.0.1:8080/v1` with `interleaved: { "field": "reasoning_content" }`.

## How it works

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
