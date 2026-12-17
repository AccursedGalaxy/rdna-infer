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

- Offline weight packing (`tools/pack_slab.py`): converts GGUF tensors into aligned dense, output, embedding, lookup, and per-layer expert slabs (`bank0.slab`..`bank39.slab`) so runtime loading does no dequantization or metadata parsing.
- Host-cached GTT expert streaming: keeps all 40 expert banks (`11.28 GiB`) in `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` GTT memory so `vkQueueSubmit` has ~33 us submit overhead with no userptr page-fault stalls.
- Per-layer VRAM LRU cache: stripes resident expert slots across 8 storage buffers (`9,208` slots on a 16 GB card while keeping >2.2 GiB free) with hit protection and transient fallback slots for bursty layers.
- Host-resident sparse KV: keeps the 10-layer QSA KV history in host RAM and gathers only selected rows per step, avoiding gigabytes of static KV VRAM allocation at 128K+.
- Hand-tuned Wave32 SPIR-V kernels (`shaders/`): `v_dot4_i32_i8` tiled dense GEMMs (`mmq64`, `mmq`), 2-row-per-thread grouped MoE tiles (`moe_gu`, `moe`), folded WY-GDN recurrence (`gdn_prepare`, `gdn_apply`), and 2-head GQA KV-sharing sparse attention (`qsa`).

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

## Status

Phases 0 through 4 (kill-switches, 4-layer slice, 40-layer engine, deep-context 128K decode, fast prefill, and the native C++20 CLI + OpenAI-compatible server with tool calling and prefix caching) are implemented. Single-token decode stays the default because Phase 1d measured MTP-4 slower than single-token decode (69.8 vs 86-101 tok/s). See `STATUS.md` for the detailed milestone log.
