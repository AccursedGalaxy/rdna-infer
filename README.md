# rdna-infer

Bare-metal C++20 Vulkan inference engine for consumer 16 GB AMD GPUs, built for large Mixture-of-Experts coding models at long context (16K to 128K+).

It uses the Vulkan C API directly with no `ggml`, no GGUF runtime loader, and no ROCm stack. Weights are packed offline into GPU-native slabs, cold experts stream from host RAM over PCIe, hot experts stay in a per-layer VRAM LRU cache, sparse KV history lives in host RAM, and every compute shader is written in GLSL and checked against Mesa RADV ACO disassembly.

## Phase 3 probe performance

All numbers below were measured on a single AMD Radeon RX 6800 XT (`gfx1030`, 16,368 MiB VRAM, 72 CUs, 512 GB/s GDDR6, PCIe 4.0 x16) running `Mesa 26.2.5-arch1.1` (Vulkan `1.4.354`), `amdgpu` power profile `auto` (`0 BOOTUP_DEFAULT`), `pp_dpm_mclk` at `1000 MHz`, and an AMD Ryzen 7 5800X with 32 GiB DDR4. Results are specific to this hardware and should not be extrapolated to untested GPUs.

Reference model: `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (40 layers, 256 routed experts per layer, top-8 routing, 10 sparse QSA attention layers + 30 GDN recurrent layers) with its Q8_0 n-gram lookup table.

| Workload | `rdna-infer` | `llama.cpp` (Vulkan) | Speedup | Device VRAM free (min) | Peak junction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold 16K prefill (16,384 tok, chunk 256) | 12.32 s (1,330 tok/s) | 17.78 s (921 tok/s) | 1.44x | 2,227 MiB | 86-89 C |
| Prefix-cached edit TTFT (4,083 tail tok after 12,301) | 3.49 s (3.44 s prefill, 1,186 tok/s) | 4.38 s (932 tok/s) | 1.25x | 2,241 MiB | 85-88 C |
| Decode at 16K context | 97-101 tok/s | 29.4 tok/s | ~3.3x | 2,559 MiB | 73 C |
| Decode at 128K context | 91-94 tok/s | - | - | 2,551 MiB | 72 C |

Prefill numbers are the median of 3 fresh processes. Device-wide peak VRAM stayed between 14,479 MiB and 14,828 MiB across all runs, keeping at least 2,227 MiB free above the 2,048 MiB desktop reserve target.

### Verification

Every kernel and run passed:
- `VK_LAYER_KHRONOS_validation` with `val_errors=0` and `non_finite=0`.
- Mesa RADV ACO shader checks (`RADV_DEBUG=shaders,shaderstats`) with 0 spilled SGPRs, 0 spilled VGPRs, and 0 scratch bytes across all pipelines.
- Bit-exact greedy decode parity (`0` ULP diff across 248,320 logits) against the pinned reference captures at 16K and 128K context.
- Exact prefill logit parity against the validated prefill reference (`winner=760`, cosine `0.97975363` against the reference prompt logits).

## Architecture

- Offline weight packing (`tools/pack_slab.py`): converts GGUF tensors into aligned dense, output, embedding, lookup, and per-layer expert slabs (`bank0.slab`..`bank47.slab`) so runtime loading does no dequantization or metadata parsing. Supports `qwen4exp` (`Swift`) and `qwen35moe` (`Ornith-35B`, `Qwen3.5-122B`) across `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, and `Q6_K` routed experts.
- Host-cached GTT streaming and 3-tier Zero-D2H SLRU cache (`src/tiered_cache.hpp`, `src/io_uring_reader.hpp`): models that fit in GTT stream directly from `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory (~33 us submit overhead). Models whose expert banks exceed RAM/GTT (such as `Qwen3.5-122B` at 30.09 GiB of experts) automatically switch to an exclusive 3-tier cache (`VRAM L1 -> GTT/RAM L2 -> NVMe L3` via `io_uring` with a persistent 4-thread `pread` fallback and 4-thread AVX2 `CopyPool`), with zero device-to-host evictions (`d2h=0`).
- Dual-horizon residual-guided prefetch: uses the current layer's residual with side-effect-free `router` op 2 (`78-82%` top-8 recall at `L+1`, `70-74%` at `L+2`) to drive async `transfer`-queue `L2 -> L1` PCIe uploads and ping-pong `L3-NVMe -> L2-RAM` reads two layers ahead of demand.
- Adaptive-K exact n-gram self-speculative decoding (`src/ngram_draft.hpp`, `src/spec_decode.hpp`): enabled by default (`--spec-max-k 8`, disable with `--no-spec`). Matches prompt and history suffixes with zero extra weights, verifies batches in a single dense/output pass with unique-expert grouped MoE, and rolls back GDN recurrent state without extra forward passes (`0.45-0.7 ms/step`). Greedy output is byte-identical to `--no-spec`.
- Host-resident KV history: keeps QSA/GQA KV history in host RAM (gathering selected rows for sparse `qwen4exp` and scanning host KV for dense `qwen35moe`), avoiding multi-gigabyte static KV VRAM allocations.
- Hand-tuned Wave32/Wave64 SPIR-V kernels (`shaders/`): `v_dot4_i32_i8` tiled dense GEMMs (`mmq64`, `mmq`), 2-row-per-thread grouped MoE tiles (`moe_gu`, `moe`), folded WY-GDN recurrence (`gdn_prepare`, `gdn_apply`), and GQA attention (`qsa`).

## Build

Requires CMake 3.20+, a C++20 compiler, Vulkan headers and loader, `glslc` and `spirv-val`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer -j 2
cmake --build build --target vk_slice -j 2
cmake --build build --target test_phase4_cpu -j 2
./build/test_phase4_cpu
```

## Running and serving

Run GPU binaries through `scripts/safe_gpu_run.sh` with exclusive GPU access. The guard checks CPU and GPU temperatures and enforces a timeout.

### 1. Pack a model bundle once

`tools/pack_slab.py` converts a GGUF checkpoint into packed slabs plus `manifest.json` and `tokenizer.bin`:

```sh
python3 tools/pack_slab.py <model.gguf> <model-dir> --full-lookup <ngram-lookup.gguf>
```

If slabs are already packed in `<model-dir>`, export only the manifest and tokenizer with `--meta-only`.

### 2. Run from the CLI

`rdna-infer run` loads the bundle directly in C++20 with no Python runtime. Use `-i` for an interactive session and `--raw` to bypass the chat template.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- \
  ./build/rdna-infer run <model-dir> -p "Write a C function that returns the larger of two integers." --stats --validate
```

### 3. Serve any OpenAI-compatible harness

`rdna-infer serve` exposes `/v1/chat/completions` (streaming SSE and non-streaming JSON), `/v1/models`, and `/health`, with native Qwen4 tool calling, `<think>` reasoning separation, OpenAI sampling controls (`temperature=1.0` default matching Swift's GGUF, `top_p=0.95`, `top_k=20`, `presence_penalty`, `frequency_penalty`, `repeat_last_n`), a repetition-only `<think>` loop-breaker (`--no-think-loop-breaker` to disable), automatic VRAM LRU sizing (keeping at least 2,048 MiB free), and automatic host-RAM prefix caching across turns.

```sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  SAFE_GPU_RUN_PROFILE=terminal-bench SAFE_GPU_RUN_MARGIN_C=5 SAFE_GPU_RUN_COMPUTE=1 \
  ./scripts/safe_gpu_run.sh --timeout 14400 --max-junction 105 --cooldown 6 -- \
  ./build/rdna-infer serve runs/phase1b --host 127.0.0.1 --port 8080 \
    --ctx 262144 --vram-reserve-mb 2500 --chunk 512 --reasoning-effort low
```

### 4. Use OpenCode

The launcher opens OpenCode with Swift (low), 262,144 tokens of context, up to 65,536 output tokens, temperature 1.0 and automatic compaction. Use `/models` to switch to Swift (high) during a session. Both choices use the same loaded weights. Switching effort changes the first system message, so the first request at a new effort needs a fresh prefill.

```sh
# Start OpenCode and keep the server warm after exit
python3 scripts/opencode_rdna.py --daemon

# Reconnect from another project, or run for one session if no daemon is up
python3 scripts/opencode_rdna.py

# Start with Swift (high) on the same server
python3 scripts/opencode_rdna.py --effort high

# Release VRAM before gaming or changing presets
python3 scripts/opencode_rdna.py --stop-daemon

# Fast preset (128K context, 16K output)
python3 scripts/opencode_rdna.py --fast
```

The daemon unloads 15 minutes after the last OpenCode client exits. Set `--daemon --idle-timeout 300` for five minutes or `--daemon --idle-timeout 0` to disable idle shutdown. The GPU guard still enforces a four-hour limit from startup by default. Reconnecting leaves that deadline unchanged. Stop the daemon before changing server or guard settings.

The server keeps up to three recent prefixes in host RAM within the existing `--prefix-cache-mb` budget (2,048 MiB by default). A prefix includes the effort, tool definitions and leading system and developer messages. The server checks every token before reuse. Your new question and any uncached history still need processing. Shutdown clears the cache.

For manual OpenCode configuration, add both models to `opencode.json`. An explicit `reasoning_effort` in an API request takes precedence over the model name.

```json
{
  "enabled_providers": ["local"],
  "provider": {
    "local": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Local (rdna-infer)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "Swift-Low": {
          "name": "Swift (low)",
          "tool_call": true,
          "limit": { "context": 262144, "output": 65536 },
          "interleaved": { "field": "reasoning_content" },
          "options": { "reasoningEffort": "low" }
        },
        "Swift-High": {
          "name": "Swift (high)",
          "tool_call": true,
          "limit": { "context": 262144, "output": 65536 },
          "interleaved": { "field": "reasoning_content" },
          "options": { "reasoningEffort": "high" }
        }
      }
    }
  },
  "model": "local/Swift-Low",
  "small_model": "local/Swift-Low",
  "compaction": { "auto": true, "background": false, "buffer": "15%", "keep": { "tokens": 8192 } }
}
```

### Live OpenCode & Terminal-Bench 2.1 checks (RX 6800 XT)

Measured with `build/rdna-infer` (`temp=1.0`, `--chunk 512`, `ctx=262144`, `vram-reserve-mb=2500`, `COMPUTE` power profile, no Vulkan validation layer during timed runs):

| Task (Terminal-Bench 2.1) | Effort | Outcome | Agent time | Turns | Loop breaks | Peak GPU / CPU |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `fix-git` | `low` | Pass (1.0) | 33.0 s | 13 | 0 | 69 C / 40 C |
| `fix-git` | `high` | Pass (1.0) | 62.8 s | 14 | 0 | 72 C / 37 C |
| `multi-source-data-merger` | `low` | Pass (1.0) | 38.0 s | 7 | 0 | 69 C / 40 C |
| `multi-source-data-merger` | `high` | Pass (1.0) | 54.5 s | 6 | 0 | 70 C / 40 C |
| `largest-eigenval` | `low` | Timeout (16/27) | 900.2 s | 71 | 0 | 89 C / 38 C |

Server startup took 5.8-6.0 s, decode ran at 92-103 tok/s up to 104K context with >= 2,623 MiB free VRAM, and zero repetition loops occurred across 127 total turns (fixing the earlier `temp=0.6` thinking-close loops). `low` effort ran 1.4-1.9x faster than `high` on standard coding tasks; use `--effort high` for hard algorithmic tasks.

### Uncapped OpenCode comparison vs `llama.cpp`

Single-run head-to-head on the same repository bug-fix task (fix streaming completion validation in `scripts/phase5.py`, add mocked HTTP regression tests in `tests/test_phase5.py`, and run `unittest`). All three runs were uncapped (no CPU quota, no Vulkan validation layer) on the same RX 6800 XT with OpenCode 2.5.1, 262,144 context, 65,536 max output, and `low` reasoning effort.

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

All three runs solved the bug and wrote regression tests that fail on the unpatched code; `IQ4_XS` passed on its first test run with 5 new regression tests. For models whose expert banks exceed Linux AMDGPU's default 50%-RAM GTT cap (16.25 GiB for `IQ4_XS` on 32 GiB RAM), `rdna-infer` automatically pins the overflow layers 100% resident in VRAM so no kernel boot parameters are needed. Unlike the 3-process medians in the Phase 3 table above, this is a single agent run on one task; `llama.cpp` used its tuned `-ncmoe 12 -t 2` 262K preset (offloading 12 MoE layers to CPU).

The Phase 3 probe benchmarks still use `vk_slice`.

```sh
# 16K cold prefill (timed)
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- \
  ./build/vk_slice prefill runs/phase1b runs/phase2-deep-context/16.txt --chunk 256 --timed

# Decode benchmark at 16K or 128K
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json \
  ./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- \
  ./build/vk_slice bench runs/phase1b runs/phase2-deep-context/c16 runs/phase2-deep-context/c16 79
```

## Multi-model, 122B MoE, and self-speculation (RX 6800 XT)

All runs below used the same single AMD Radeon RX 6800 XT (`gfx1030`, 16,368 MiB VRAM) + Ryzen 7 5800X + 32 GiB DDR4 + NVMe host with stock Linux GTT (no kernel boot tweaks), `Mesa 26.2.5-arch1.1` (Vulkan `1.4.354`), `amdgpu` power profile `COMPUTE`, `pp_dpm_mclk` at `1000 MHz`, `io_uring` enabled, `val_errors=0` under `VK_LAYER_KHRONOS_validation` on correctness runs, and 0 ACO SGPR/VGPR spills or scratch bytes.

### `Qwen3.5-122B-A10B-UD-IQ2_XXS` (35 GiB GGUF / 30.09 GiB experts) vs `llama.cpp` (`9a0a0c9`, Vulkan + `moe-cache`)

Matched 3-turn C++20 coding conversation over HTTP `/v1/chat/completions` (`4,407` Turn-1 prompt tokens, `16,384` context, `temperature=0`, `max_tokens=256` per turn, thinking off, `>= 2,048 MiB` free VRAM guard). Both engines ran the same `Qwen3.5-122B-A10B-UD-IQ2_XXS` weights. On `llama.cpp` (`9a0a0c9`), `--moe-cache-mib 7680` and `8192` tripped the 2,048 MiB free VRAM floor during allocation; `6144` (default 4 slots) and `7168` (`-np 1`) both ran cleanly, and `--moe-cache-cpu-share 0.5` was slower (`7.31-10.24 tok/s`, `134.80 s` total).

| Metric | `llama.cpp` `9a0a0c9` (`-cmoe --moe-cache-mib 6144`) | `llama.cpp` `9a0a0c9` (`-np 1 --moe-cache-mib 7168`) | `rdna-infer` (`--no-spec`) | `rdna-infer` (default self-spec) |
| --- | ---: | ---: | ---: | ---: |
| Server startup | 16.81 s | 14.58 s | 10.85 s cold / 2.51 s warm FS | 3.01 s warm FS |
| Turn 1 cold 4.4K TTFT | 36.24 s (122 tok/s) | 35.30 s (125 tok/s) | 26.02 s (169 tok/s) | 26.77 s (165 tok/s) |
| Turns 2-3 warm TTFT | 4.92-5.45 s | 5.10-5.80 s | 1.19-1.31 s | 1.17-1.27 s |
| Decode (Turns 1 / 2 / 3) | 11.39 / 12.66 / 12.09 tok/s | 11.50 / 11.54 / 12.09 tok/s | 25.08 / 24.08 / 22.63 tok/s | 24.51 / 22.57 / 21.94 tok/s |
| Total 3-turn time (768 gen tok) | 110.23 s | 111.56 s | 60.53 s (1.82x) | 62.53 s (1.76x) |
| Peak GPU junction / CPU `Tctl` | 67 C / 70.6 C | 67 C / 70.4 C | 69 C / 69.5 C | 69 C / 49.8 C |
| Min free VRAM | 3,440 MiB | 2,861 MiB | 2,359 MiB | 2,428 MiB |

On this greenfield code-writing prompt, `rdna-infer --no-spec` ran 1.9-2.2x faster on decode and 1.82x faster end-to-end than `llama.cpp` with Vulkan `moe-cache`. N-gram self-speculation carries a small overhead when generating brand-new code (21.9-24.5 vs 22.6-25.1 tok/s) and speeds up repetitive code-editing turns to 28.8-30.4 tok/s.

### `Qwen3.5-122B` long-context scaling (16K and 122K)

- **16K needle retrieval (`16,434` prompt tokens):** retrieved the planted needle verbatim after cold prefill at `136.8 tok/s`, reused `16,446` prefix tokens on Turn 2 in `1.17 s`, and decoded at `24.19 tok/s` (`84 C` peak junction, `2,122 MiB` min free VRAM).
- **122K coding prompt (`121,829` prompt tokens, `--ctx 147456`, `--no-think`):** processed the cold prompt in `874.16 s` (`139.37 tok/s`) by tiling dense attention and borrowing 905 expanded-KV slots for experts during prefill, reused `122,771` tokens on Turn 2 in `1.87 s`, and generated two replies at `16.27` and `17.70 tok/s` (`96 C` peak junction, `68.6 C` CPU, `13,941 MiB` peak device VRAM, `2,426 MiB` min free VRAM). Replaying the 121,827-token prefix matched all 38,489,600 recomputed logits byte for byte with zero validation errors.

### Adaptive-K n-gram self-speculation on code edits (3-turn refactor, `temp=0`)

| Model | Turn 1 (cold) | Turn 2 (edit) | Turn 3 (edit) | Peak verify (`rows=9`) | Free VRAM | Peak junction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3.5-122B` (`IQ2_XXS`) | 23.6 tok/s | 30.3 tok/s | 28.8-30.4 tok/s | 255 ms (83 ms GPU) | 2,184-2,250 MiB | 66-76 C |
| `Swift-IQ4_XS` (35B) | 89.8 tok/s | 125.6 tok/s | 170.5 tok/s | 39.2 ms (229.6 tok/s) | 2,354 MiB | 83 C |
| `Ornith-1.5-35B` (`Q4_K_M`, `--validate` ON) | 97.6 tok/s | 114.6 tok/s | 130.4 tok/s | 38.9 ms | 2,349 MiB | 75 C |

On `Qwen3.5-122B`, all 10 `test_prefill --verify` cases (`rows=2..9`, `accepted=0`, partial, and full `accepted=8`) passed byte for byte (`exact=1`), and the 3-turn 1,533-token greedy benchmark matched `--no-spec` byte for byte (`cmp`).

## Status

`rdna-infer` supports `qwen4exp` (`Swift` 35B `IQ3_XXS`/`IQ4_XS`) and `qwen35moe` (`Ornith` 35B `Q4_K_M`, `Qwen3.5-122B-A10B` `IQ2_XXS`) with a native C++20 CLI and OpenAI-compatible HTTP server, prefix caching, 3-tier Zero-D2H streaming (`VRAM -> RAM/GTT -> NVMe io_uring`), dual-horizon residual prefetch, and adaptive-K exact n-gram self-speculation (`--no-spec` to disable). See [STATUS.md](STATUS.md) for the full milestone log and [docs/daily-coding.md](docs/daily-coding.md) for daily operating notes and limits.
