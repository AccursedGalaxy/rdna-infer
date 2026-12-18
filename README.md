# rdna-infer

Bare-metal C++20 Vulkan inference engine for running large Mixture-of-Experts coding models at long context (16K to 256K) on a single 16 GB AMD GPU.

It talks to the Vulkan C API directly with no `ggml`, no runtime GGUF loader, and no ROCm stack. Weights are packed offline into GPU-aligned slabs (`tools/pack_slab.py`). Models that fit in host GTT stream cold experts straight over PCIe; larger models (such as 122B MoEs on 32 GiB RAM) run through an exclusive 3-tier cache (`VRAM L1 -> GTT/RAM L2 -> NVMe L3` via `io_uring`). KV history stays in host RAM, and every compute shader is written in GLSL and checked against Mesa RADV ACO disassembly.

## Supported models & formats

- Architectures: `qwen4exp` (30 GDN + 10 sparse QSA layers with n-gram lookup, e.g. `Swift-Qwen4-35B-A3B`) and `qwen35moe` (3 GDN + 1 dense gated GQA repeating, e.g. `Ornith-1.5-35B`, `Qwen3.5-122B-A10B`).
- Routed expert quants: `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q6_K`.
- Runtime interfaces: standalone CLI (`rdna-infer run`), OpenAI-compatible HTTP/SSE server (`rdna-infer serve`) with Qwen4/Qwen3.5 tool calling and `<think>` reasoning separation, and an OpenCode launcher (`scripts/opencode_rdna.py`).

## Test hardware & verification rules

All measurements below were taken on one desktop machine:
- GPU: AMD Radeon RX 6800 XT (`gfx1030`, 16,368 MiB VRAM, 72 CUs, 512 GB/s GDDR6, PCIe 4.0 x16)
- Host: AMD Ryzen 7 5800X, 32 GiB DDR4 (stock Linux 15.62 GiB GTT cap, no kernel boot tweaks), NVMe SSD
- Driver: `Mesa 26.2.5-arch1.1` (Vulkan `1.4.354`), `pp_dpm_mclk` at `1000 MHz`
- Reserve target: `>= 2,048 MiB` free device-wide VRAM at all times

Results are specific to this hardware and should not be extrapolated to untested GPUs. Every kernel and model path passed `VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`), Mesa RADV ACO checks (`RADV_DEBUG=shaders,shaderstats`: 0 spilled SGPRs/VGPRs, 0 scratch bytes), and bit-exact greedy parity against pinned references.

## Benchmarks

### 1. `Qwen3.5-122B-A10B-UD-IQ2_XXS` (35 GiB GGUF / 30.09 GiB experts) vs `llama.cpp` (`9a0a0c9`)

Matched 3-turn C++20 coding conversation over HTTP `/v1/chat/completions` (`4,407` Turn-1 prompt tokens, `16,384` context, `temperature=0`, `max_tokens=256` per turn, thinking off, `amdgpu` power profile `COMPUTE`, `>= 2,048 MiB` free VRAM guard). Both engines ran the same `IQ2_XXS` weights.

On `llama.cpp` (`9a0a0c9`, Vulkan with `moe-cache`), `--moe-cache-mib 7680` and `8192` tripped the 2,048 MiB VRAM floor during allocation. `6144` (default 4 slots) and `7168` (`-np 1`) both ran cleanly; `--moe-cache-cpu-share 0.5` was slower (`7.31-10.24 tok/s`, `134.80 s` total).

| Metric | `llama.cpp` `9a0a0c9` (`-cmoe --moe-cache-mib 6144`) | `llama.cpp` `9a0a0c9` (`-np 1 --moe-cache-mib 7168`) | `rdna-infer` (`--no-spec`) | `rdna-infer` (default self-spec) |
| --- | ---: | ---: | ---: | ---: |
| Server startup | 16.81 s | 14.58 s | 10.85 s cold / 2.51 s warm FS | 3.01 s warm FS |
| Turn 1 cold 4.4K TTFT | 36.24 s (122 tok/s) | 35.30 s (125 tok/s) | 26.02 s (169 tok/s) | 26.77 s (165 tok/s) |
| Turns 2-3 warm TTFT | 4.92-5.45 s | 5.10-5.80 s | 1.19-1.31 s | 1.17-1.27 s |
| Decode (Turns 1 / 2 / 3) | 11.39 / 12.66 / 12.09 tok/s | 11.50 / 11.54 / 12.09 tok/s | 25.08 / 24.08 / 22.63 tok/s | 24.51 / 22.57 / 21.94 tok/s |
| Total 3-turn time (768 gen tok) | 110.23 s | 111.56 s | 60.53 s (1.82x) | 62.53 s (1.76x) |
| Peak GPU junction / CPU `Tctl` | 67 C / 70.6 C | 67 C / 70.4 C | 69 C / 69.5 C | 69 C / 49.8 C |
| Min free VRAM | 3,440 MiB | 2,861 MiB | 2,359 MiB | 2,428 MiB |

On this greenfield code-writing prompt, `rdna-infer --no-spec` ran 1.9-2.2x faster on decode and 1.82x faster end-to-end than `llama.cpp` with Vulkan `moe-cache`. N-gram self-speculation adds a small overhead on brand-new code (21.9-24.5 vs 22.6-25.1 tok/s) and speeds up repetitive code-editing turns to 28.8-30.4 tok/s.

### 2. `Qwen3.5-122B` at 16K and 122K context

- **16K needle retrieval (`16,434` prompt tokens):** retrieved the planted needle verbatim after cold prefill at `136.8 tok/s`, reused `16,446` prefix tokens on Turn 2 in `1.17 s`, and decoded at `24.19 tok/s` (`84 C` peak junction, `2,122 MiB` min free VRAM).
- **122K coding prompt (`121,829` prompt tokens, `--ctx 147456`, `--no-think`, `COMPUTE`):** processed the cold prompt in `874.16 s` (`139.37 tok/s`) by tiling dense attention and borrowing 905 expanded-KV slots for experts during prefill, reused `122,771` tokens on Turn 2 in `1.87 s`, and generated two replies at `16.27` and `17.70 tok/s` (`96 C` peak junction, `68.6 C` CPU, `13,941 MiB` peak device VRAM, `2,426 MiB` min free VRAM). Replaying the 121,827-token prefix matched all 38,489,600 recomputed logits byte for byte with zero validation errors.

### 3. Adaptive-K n-gram self-speculation on code edits (3-turn refactor, `temp=0`)

| Model | Turn 1 (cold) | Turn 2 (edit) | Turn 3 (edit) | Peak verify (`rows=9`) | Free VRAM | Peak junction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-122B` (`IQ2_XXS`) | 23.6 tok/s | 30.3 tok/s | 28.8-30.4 tok/s | 255 ms (83 ms GPU) | 2,184-2,250 MiB | 66-76 C |
| `Swift-IQ4_XS` (35B) | 89.8 tok/s | 125.6 tok/s | 170.5 tok/s | 39.2 ms (229.6 tok/s) | 2,354 MiB | 83 C |
| `Ornith-1.5-35B` (`Q4_K_M`, `--validate` ON) | 97.6 tok/s | 114.6 tok/s | 130.4 tok/s | 38.9 ms | 2,349 MiB | 75 C |

On `Qwen3.5-122B`, all 10 `test_prefill --verify` cases (`rows=2..9`, `accepted=0`, partial, and full `accepted=8`) passed byte for byte (`exact=1`), and the 3-turn 1,533-token greedy run matched `--no-spec` byte for byte (`cmp`).

### 4. Uncapped OpenCode bug-fix comparison (35B `Swift` vs `llama.cpp`)

Single-run head-to-head on the same repository bug-fix task (fix streaming completion validation in `scripts/phase5.py`, add mocked HTTP regression tests in `tests/test_phase5.py`, and run `unittest`). All three runs used OpenCode 2.5.1, 262,144 context, 65,536 max output, `low` reasoning effort, no CPU quota, and no Vulkan validation layer. `llama.cpp` used its tuned `-ncmoe 12 -t 2` 262K preset.

| Metric | `rdna-infer` `IQ4_XS` (4-bit) | `rdna-infer` `IQ3_XXS` (3-bit) | `llama.cpp` `IQ3_XXS` (3-bit) |
| --- | ---: | ---: | ---: |
| Grader result | Pass (18/18 public, 2/2 hidden) | Pass (14/14 public, 2/2 hidden) | Pass (14/14 public, 2/2 hidden) |
| Cold server startup | 6.42 s | 6.41 s | 7.02 s |
| End-to-end wall time | 83.16 s | 112.48 s | 157.52 s |
| Generated tokens / turns | 5,265 tok (7 turns) | 9,310 tok (11 turns) | 4,629 tok (10 turns) |
| 10.7K file-read prefill (Turn 1 TTFT) | 12.20 s | 8.26 s (1,326 tok/s) | 10.70 s (999 tok/s) |
| Decode speed (12K-23K ctx) | 78.9-86.9 tok/s | 101.7-103.6 tok/s | 33.3-33.9 tok/s |
| Peak GPU junction / CPU `Tctl` | 79 C / 58.0 C | 81 C / 54.2 C | 84 C / 69.6 C |
| Minimum free VRAM | 2,686 MiB | 2,690 MiB | 2,186 MiB |

`Swift-IQ4_XS` banks are 16.25 GiB, slightly above Linux AMDGPU's default 15.62 GiB GTT cap on 32 GiB RAM. `rdna-infer` pins the overflow layers in VRAM automatically so no kernel boot parameters are needed.

### 5. Matched Terminal-Bench 2.1 accuracy & wait-time comparison (35B vs 122B)

Five tasks from [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1/tree/12b7565679ce5006230b820666353673a133db93) (seed `20261216`) run with OpenCode 2.5.1 in isolated rootless containers on `build/rdna-infer` (`temp=1.0`, `--chunk 512`, `COMPUTE`, no Vulkan validation layer, `0` thermal trips across all 15 runs). No wall-clock cap was imposed on the agent; runs stopped only on completion or hard spiral/stall/thermal guards (120 turns, 6 identical consecutive tool calls, 4 think-loop breaks, 3 consecutive output-cap hits, 300 s stall, 105 C GPU junction, 85 C CPU `Tctl`, 2,048 MiB free VRAM):

| Task (grader checks) | `Swift-35B (IQ4_XS)` | `Ornith-1.5-35B (Q4_K_M)` | `Qwen3.5-122B (IQ2_XXS)` |
| --- | --- | --- | --- |
| `fix-git` (2) | **Pass** 2/2 (52 s, 10 t, 86 tok/s) | **Pass** 2/2 (97 s, 16 t, 89 tok/s) | **Pass** 2/2 (150 s, 12 t, 21 tok/s) |
| `sanitize-git-repo` (3) | **Pass** 3/3 (80 s, 12 t, 96 tok/s) | **Pass** 3/3 (357 s, 19 t, 61 tok/s) | **Pass** 3/3 (584 s, 17 t, 21 tok/s) |
| `largest-eigenval` (3) | **Pass** 3/3 (149 s, 10 t, 86 tok/s) | Spiral (turns) 0/3 (4,594 s, 120 t, 54 tok/s) | **Pass** 3/3 (2,018 s, 75 t, 21 tok/s) |
| `custom-memory-heap-crash` (6) | **Pass** 6/6 (533 s, 24 t, 84 tok/s) | **Pass** 6/6 (325 s, 22 t, 77 tok/s) | Fail 4/6 (1,399 s, 51 t, 23 tok/s) |
| `db-wal-recovery` (7) | Fail 0/7 (418 s, 21 t, 86 tok/s) | Stall 5/7 (2,482 s, 31 t, 54 tok/s) | Spiral (think) 5/7 (1,627 s, 68 t, 24 tok/s) |
| **Tasks passed** | **4 / 5** | **3 / 5** | **3 / 5** |
| **Checks passed** | **14 / 21 (66.7%)** | **16 / 21 (76.2%)** | **17 / 21 (81.0%)** |
| **Avg time on solved tasks** | **203.3 s (3.4 min)** | **259.6 s (4.3 min)** | **917.3 s (15.3 min)** |
| **Total agent time (5 tasks)** | **1,231 s (20.5 min)** | **7,855 s (130.9 min)** | **5,778 s (96.3 min)** |
| **Weighted decode (peak)** | **85.5 tok/s** (120.7) | **56.4 tok/s** (125.7) | **22.4 tok/s** (26.1) |
| **Peak GPU / min free VRAM** | 91 C / 2,797 MiB | 99 C / 2,405 MiB | 93 C / 2,194 MiB |

Removing the wall-clock cap gave `Qwen3.5-122B (IQ2_XXS)` the highest partial-check score (17/21 vs 16/21 for `Ornith` and 14/21 for `Swift`), including solving `largest-eigenval` in 33.6 minutes and passing 5/7 checks on `db-wal-recovery` where `Swift` scored 0/7. On full task solves, 4-bit `Swift-35B (IQ4_XS)` still finished ahead (4/5 vs 3/5) while taking 4.5x less time per solved task (3.4 min vs 15.3 min) and 4.7x less total time across the suite. For interactive coding on a 16 GB card, 4-bit 35B models remain the practical default; 2-bit 122B trades a 4-5x longer wait for modestly higher check completion on harder debugging tasks.

### 6. Controlled `Swift-IQ3_XXS` probe medians (`vk_slice`, power profile `auto`)

Three fresh processes per workload on `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` with `Q8_0` lookup (`amdgpu` power profile `auto`, `1000 MHz` MCLK):

| Workload | `rdna-infer` | `llama.cpp` (Vulkan) | Speedup | Device VRAM free (min) | Peak junction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold 16K prefill (16,384 tok, chunk 256) | 12.32 s (1,330 tok/s) | 17.78 s (921 tok/s) | 1.44x | 2,227 MiB | 86-89 C |
| Prefix-cached edit TTFT (4,083 tail tok after 12,301) | 3.49 s (3.44 s prefill, 1,186 tok/s) | 4.38 s (932 tok/s) | 1.25x | 2,241 MiB | 85-88 C |
| Decode at 16K context | 97-101 tok/s | 29.4 tok/s | ~3.3x | 2,559 MiB | 73 C |
| Decode at 128K context | 91-94 tok/s | - | - | 2,551 MiB | 72 C |

## Architecture

- **Offline weight packing (`tools/pack_slab.py`):** converts GGUF tensors into aligned dense, output, embedding, lookup, and per-layer expert slabs (`bank0.slab`..`bank47.slab`). Runtime startup skips GGUF parsing and dequantization.
- **Host-cached GTT streaming and 3-tier Zero-D2H SLRU (`src/tiered_cache.hpp`, `src/io_uring_reader.hpp`):** models that fit in GTT stream from `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory (~33 us submit overhead). Larger models switch automatically to an exclusive 3-tier cache (`VRAM L1 -> GTT/RAM L2 -> NVMe L3` via `io_uring`, with a 4-thread `pread` fallback and 4-thread AVX2 `CopyPool`) with zero device-to-host evictions (`d2h=0`).
- **Dual-horizon residual-guided prefetch (`src/route_prefetch.hpp`):** runs a side-effect-free router pass (`router` op 2) on the current residual to predict `L+1` experts (~78-82% top-8 recall, driving async transfer-queue `L2 -> L1` uploads) and `L+2` experts (~70-74% recall, driving ping-pong `L3 -> L2` NVMe reads two layers ahead).
- **Adaptive-K n-gram self-speculation (`src/ngram_draft.hpp`, `src/spec_decode.hpp`):** enabled by default (`--spec-max-k 8`, disable with `--no-spec`). Matches prompt and history suffixes with zero extra weights, verifies batches in one dense/output pass with grouped unique-expert MoE, and rolls back GDN state without extra forward passes (`0.45-0.7 ms/step`). Greedy output is byte-identical to `--no-spec`.
- **Host-resident KV & expanded-KV borrowing:** keeps QSA/GQA KV history in host RAM (gathering selected rows for sparse `qwen4exp`, tiling and caching expanded KV in VRAM for dense `qwen35moe`). During 122B long-context prefill, the engine borrows expanded-KV VRAM as extra expert cache slots before rebuilding attention history for decode.
- **Hand-tuned SPIR-V kernels (`shaders/`):** `v_dot4_i32_i8` tiled dense GEMMs (`mmq64`, `mmq`), 2-row-per-thread grouped MoE tiles (`moe_gu`, `moe`), folded WY-GDN recurrence (`gdn_prepare`, `gdn_apply`), and GQA attention (`qsa`).

## Build

> **Fastest setup:** Point your coding agent at [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md) and ask it to check your AMD GPU, install dependencies, build, and smoke-test `rdna-infer` for your system.

Requires CMake 3.20+, a C++20 compiler, Vulkan headers and loader, `liburing` (`liburing-dev` on Debian/Ubuntu), `glslc`, and `spirv-val`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer test_phase4_cpu -j 2
./build/test_phase4_cpu
python3 -m unittest discover -s tests -p "test_*.py"
```

## Running and serving

Run GPU binaries through `scripts/safe_gpu_run.sh` with exclusive GPU access. The guard monitors CPU and GPU temperatures, enforces the free VRAM floor, and applies a timeout.

### 1. Pack a model bundle once

`tools/pack_slab.py` writes packed slabs, `manifest.json`, and `tokenizer.bin`:

```sh
# qwen4exp (Swift 35B with external n-gram lookup)
python3 tools/pack_slab.py <model.gguf> <model-dir> --full-lookup <ngram-lookup.gguf>

# qwen35moe (Ornith 35B, Qwen3.5-122B)
python3 tools/pack_slab.py <model.gguf> <model-dir> --full
```

If slabs are already packed in `<model-dir>`, export only the manifest and tokenizer with `--meta-only`.

### 2. Run from the CLI

`rdna-infer run` loads the bundle directly in C++20 with no Python runtime. Use `-i` for an interactive session and `--raw` to bypass the chat template.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- \
  ./build/rdna-infer run <model-dir> -p "Write a C function that returns the larger of two integers." --stats --validate
```

### 3. Serve an OpenAI-compatible API

`rdna-infer serve` exposes `/v1/chat/completions` (streaming SSE and JSON), `/v1/models`, and `/health`. Defaults match Swift's sampling metadata (`temperature=1.0`, `top_p=0.95`, `top_k=20`), with OpenAI penalty controls, a repetition-only `<think>` loop-breaker (`--no-think-loop-breaker` to disable), automatic VRAM cache sizing, and host-RAM prefix caching across turns. Non-loopback `--host` bindings require `--api-key`.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  SAFE_GPU_RUN_PROFILE=terminal-bench SAFE_GPU_RUN_MARGIN_C=5 SAFE_GPU_RUN_COMPUTE=1 \
  ./scripts/safe_gpu_run.sh --timeout 14400 --max-junction 105 --cooldown 6 -- \
  ./build/rdna-infer serve <model-dir> --host 127.0.0.1 --port 8080 \
    --ctx 262144 --vram-reserve-mb 2500 --chunk 512 --reasoning-effort low
```

### 4. Use OpenCode

`scripts/opencode_rdna.py` launches OpenCode against a guarded local server (262,144 context, up to 65,536 output tokens, temperature 1.0, automatic compaction). Use `/models` to switch between low and high reasoning effort on the same loaded weights.

```sh
# Start OpenCode and keep the server warm after exit (default 15-minute idle timeout)
python3 scripts/opencode_rdna.py --daemon

# Reconnect from another project, or start a single session if no daemon is running
python3 scripts/opencode_rdna.py

# Start with high reasoning effort
python3 scripts/opencode_rdna.py --effort high

# Release VRAM immediately
python3 scripts/opencode_rdna.py --stop-daemon

# Fast preset (128K context, 16K output)
python3 scripts/opencode_rdna.py --fast
```

The server keeps up to three recent system prefixes in host RAM within `--prefix-cache-mb` (2,048 MiB default). For manual OpenCode setup, configure `local/Swift-Low` and `local/Swift-High` against `http://127.0.0.1:8080/v1` with `interleaved: { "field": "reasoning_content" }`.

## Documentation

- [docs/AGENT_SETUP.md](docs/AGENT_SETUP.md): agent-assisted setup guide for Linux + AMD RADV hosts
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): technical deep-dive on the 3-tier cache, dual-horizon prefetch, self-speculation, and ACO-verified shaders
- [STATUS.md](STATUS.md): milestone log and measured results
- [docs/daily-coding.md](docs/daily-coding.md): 122B daily coding findings, GPU ownership rules, and competitor notes
- [docs/FRONTIER_122B_PLAN.md](docs/FRONTIER_122B_PLAN.md): 3-tier memory architecture and scaling roadmap
- [docs/repo-bench.md](docs/repo-bench.md): repository patch benchmark harness

## License

MIT. See [LICENSE](LICENSE).
