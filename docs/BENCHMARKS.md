# Benchmarks

All measurements below were taken on one desktop machine:
- **GPU:** AMD Radeon RX 6800 XT (`gfx1030`, 16,368 MiB VRAM, 72 CUs, 512 GB/s GDDR6, PCIe 4.0 x16)
- **Host:** AMD Ryzen 7 5800X, 32 GiB DDR4 (stock Linux 15.62 GiB GTT cap, no kernel boot tweaks), NVMe SSD
- **Driver:** `Mesa 26.2.5-arch1.1` (Vulkan `1.4.354`), `pp_dpm_mclk` at `1000 MHz`
- **VRAM floor:** `>= 2,048 MiB` free device-wide VRAM at all times

Results are specific to this hardware and should not be extrapolated to untested GPUs. Every kernel and model path passed `VK_LAYER_KHRONOS_validation` (`val_errors=0`, `non_finite=0`), Mesa RADV ACO checks (`RADV_DEBUG=shaders,shaderstats`: 0 spilled SGPRs/VGPRs, 0 scratch bytes), and bit-exact greedy parity against pinned references.

[JSON receipts and coverage](../benchmarks/README.md) include the saved commands, memory samples and per-turn measurements. Some older logs lack a build SHA or decode duration. Those fields are null. Rows marked historical need new runs.

## Reading the chart

The [README chart](decode-speed.png) plots decode throughput on the same scale across all four models.

- **NemoChonk Nano 95B (`UD-Q4_K_XL`, 53.4 GB MXFP4)** shows the 16K fresh coding continuation from the NemoChonk section below (43.69 vs 17.26 tok/s, 2.5x). Fresh generation uses two-token MTP with no copied spans. On 4K and 16K code edits, hybrid speculation reached 43.68 and 43.17 tok/s (2.89x and 2.86x vs `llama.cpp`).
- **NemoChonk Nano 95B (`UD-IQ2_XXS`, 26.8 GB)** shows the 4K code-edit continuation (75.1 vs 47.6 tok/s, 1.6x) using MTP plus prompt n-gram hybrid speculation. Pure MTP on fresh code reached 60.5 tok/s at 4K and 59.7 tok/s at 16K (vs 46.9 and 46.5 tok/s in `llama.cpp`).
- **[Swift 35B](../benchmarks/receipts/swift-opencode.json)** used the same `IQ3_XXS` weights for both OpenCode runs in section 4. Each server reported its own decode rates. The runs took different paths through the task. Median decode was 3.0x faster (102.3 vs 33.6 tok/s), and the task took 112.48 vs 157.52 seconds.
- **[Qwen3.5 122B](../benchmarks/receipts/qwen35-122b-chat.json)** used the three turns in section 1. The streaming client divided output tokens after the first by elapsed time after the first token. The median was 24.08 tok/s with `--no-spec` and 12.09 tok/s with the fastest `llama.cpp` cache setting tested. That gives 2.0x for decode and 1.82x for the full conversation.

## NemoChonk Nano 95B (`UD-Q4_K_XL` and `UD-IQ2_XXS`) vs `llama.cpp`

Matched 4K and 16K coding continuations (96-token cap, greedy `temperature=0`, chunk 512, `amdgpu` power profile `COMPUTE`, `>= 2,048 MiB` free VRAM guard) comparing `rdna-infer` against pinned `llama.cpp` [`18e1bd7`](https://github.com/ggml-org/llama.cpp/tree/18e1bd7e513971330432b4d0f5b217cf5237dbc1) Vulkan (`-cmoe --moe-cache-mib`, flash attention, zero CPU compute share, and upstream `draft-mtp` with the same Block 40 companion). Both engines used the pinned Unsloth `NemoChonk-Nano-95B-A7B-Preview-GGUF` weights.

### `UD-Q4_K_XL` (53.38 GB, 56/56 native MXFP4 experts)

| Workload | `rdna-infer` prefill | `llama.cpp` best prefill | `rdna-infer` cold / warm | `llama.cpp` serial cold / warm | `llama.cpp` MTP cold / warm | Warm speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K fresh code | 133.2 | 88.0 | 25.4 / **41.7** | 13.9 / 16.4 | 12.1 / 15.3 | **2.54x** |
| 4K code edit | 131.9 | 88.8 | 28.0 / **43.7** | 12.5 / 15.1 | 11.7 / 14.7 | **2.89x** |
| 16K fresh code | 145.6 | 91.6 | 26.4 / **43.7** | 15.0 / 17.3 | 13.8 / 17.2 | **2.53x** |
| 16K code edit | 144.6 | 93.2 | 28.1 / **43.2** | 13.1 / 15.1 | 11.5 / 14.1 | **2.86x** |

All speeds in tokens/s. Native serial prefill reached 134.5 to 149.3 tokens/s. On warm speculative decode, the three-tier cache served 98.95% to 99.65% of demanded experts from VRAM or host RAM (0.35% to 1.05% NVMe reads) while keeping at least 2,374 MiB free VRAM (peak 92 C junction, 76.9 C CPU Tctl). All 32 timed continuations matched token for token between engines, all 1,310,720 reference FP32 logits and 9,175,040 wide verification logits matched bit for bit, and 16K needle retrieval (`JX-4927-VQ`) plus a Python coding check passed. A separate 512-token diagnostic isolated a serial-vs-batched divergence inside the `llama.cpp` Vulkan target; none of the 4K or 16K benchmark runs diverged.

### `UD-IQ2_XXS` (26.76 GB, 0 bytes NVMe reads in warm decode)

| Workload | `llama.cpp` serial | `llama.cpp` MTP | `rdna-infer` MTP | `rdna-infer` hybrid | Best speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K fresh code | 46.9 | 44.7 | **60.5** | - | **1.29x** |
| 16K fresh code | 46.5 | 45.0 | **59.7** | - | **1.28x** |
| 4K code edit | 47.6 | 45.1 | 61.0 | **75.1** *(76.4 peak)* | **1.58x** |
| 16K code edit | 46.5 | 46.2 | 58.9 | **72.9** | **1.57x** |

All speeds in tokens/s (first warm pass). Tightly packed per-bank expert slabs reclaimed 3,984 MiB so all 14,336 experts fit in VRAM plus host RAM with zero storage reads during timed warm decode. Native prefill reached 219.6 tokens/s at 4K (5.15x vs `llama.cpp` 42.6) and 223.6 tokens/s at 16K (2.22x vs 100.8). Cold decode reached 57.4 to 69.9 tokens/s across MTP and hybrid runs (vs 12.6 to 18.3 serial in `llama.cpp`). Minimum free VRAM was 2,201 MiB across matched runs (peak 94 C junction, 0 validation errors, 0 ACO spills/scratch, 56/56 matched passes). These are 96-token coding samples on one machine; broader workloads and unquantized quality comparisons remain open.

## 1. `Qwen3.5-122B-A10B-UD-IQ2_XXS` vs `llama.cpp` (`9a0a0c9`)

Matched 3-turn C++20 coding conversation over HTTP `/v1/chat/completions` (`4,407` Turn-1 prompt tokens, `16,384` context, `temperature=0`, `max_tokens=256` per turn, thinking off, `amdgpu` power profile `COMPUTE`, `>= 2,048 MiB` free VRAM guard). Both engines ran the same 35 GiB `IQ2_XXS` weights (30.09 GiB routed experts).

**How we sized the llama.cpp cache.** We set `--moe-cache-mib` manually on [`9a0a0c9`](https://github.com/ggml-org/llama.cpp/blob/9a0a0c97b0614a1ac773eb3f7a5e36392bb3fea5/docs/moe-cache.md). That revision predates [`--moe-cache-fit`](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md#picking-the-arguments), so we haven't benchmarked automatic sizing. At 7,680 and 8,192 MiB, free VRAM fell below 2,048 MiB during allocation and the guard stopped both runs. The largest cache we tested successfully was 7,168 MiB with one slot (`-np 1`). The fastest run used 6,144 MiB with the default four slots. Adding `--moe-cache-cpu-share 0.5` at 7,168 MiB slowed the conversation to 134.80 s (7.31 to 10.24 tok/s).

| Metric | `llama.cpp` (`-cmoe --moe-cache-mib 6144`) | `llama.cpp` (`-np 1 --moe-cache-mib 7168`) | `rdna-infer` (`--no-spec`) | `rdna-infer` (default self-spec) | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Server startup | 16.81 s | 14.58 s | 10.85 s cold / 2.51 s warm FS | 3.01 s warm FS | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |
| Turn 1 cold 4.4K TTFT | 36.24 s (122 tok/s) | 35.30 s (125 tok/s) | 26.02 s (169 tok/s) | 26.77 s (165 tok/s) | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |
| Turns 2-3 warm TTFT | 4.92-5.45 s | 5.10-5.80 s | 1.19-1.31 s | 1.17-1.27 s | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |
| Decode (Turns 1 / 2 / 3) | 11.39 / 12.66 / 12.09 tok/s | 11.50 / 11.54 / 12.09 tok/s | 25.08 / 24.08 / 22.63 tok/s | 24.51 / 22.57 / 21.94 tok/s | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |
| Total 3-turn time (768 gen tok) | 110.23 s | 111.56 s | 60.53 s (1.82x) | 62.53 s (1.76x) | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |
| Peak GPU junction / CPU `Tctl` | 67 C / 70.6 C | 67 C / 70.4 C | 69 C / 69.5 C | 69 C / 49.8 C | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |
| Min free VRAM | 3,440 MiB | 2,861 MiB | 2,359 MiB | 2,428 MiB | [JSON](../benchmarks/receipts/qwen35-122b-chat.json) |

On this greenfield code-writing prompt, `rdna-infer --no-spec` ran 1.9-2.2x faster on decode and 1.82x faster end-to-end than `llama.cpp` with Vulkan `moe-cache`. N-gram self-speculation adds a small overhead on brand-new code (21.9-24.5 vs 22.6-25.1 tok/s) and speeds up repetitive code-editing turns to 28.8-30.4 tok/s.

## 2. `Qwen3.5-122B` at 16K and 122K context

- [Historical only](../benchmarks/README.md#missing-runs) · **16K needle retrieval (`16,434` prompt tokens):** retrieved the planted needle verbatim after cold prefill at `136.8 tok/s`, reused `16,446` prefix tokens on Turn 2 in `1.17 s`, and decoded at `24.19 tok/s` (`84 C` peak junction, `2,122 MiB` min free VRAM).
- [JSON](../benchmarks/receipts/qwen35-122b-122k.json) · **122K coding prompt (`121,829` prompt tokens, `--ctx 147456`, `--no-think`, `COMPUTE`):** processed the cold prompt in `874.16 s` (`139.37 tok/s`) by tiling dense attention and borrowing 905 expanded-KV slots for experts during prefill, reused `122,771` tokens on Turn 2 in `1.87 s`, and generated two replies at `16.27` and `17.70 tok/s` (`96 C` peak junction, `68.6 C` CPU, `13,941 MiB` peak device VRAM, `2,426 MiB` min free VRAM). Replaying the 121,827-token prefix matched all 38,489,600 recomputed logits byte for byte with zero validation errors.

## 3. Adaptive-K n-gram self-speculation on code edits (3-turn refactor, `temp=0`)

| Model | Turn 1 (cold) | Turn 2 (edit) | Turn 3 (edit) | Peak verify (`rows=9`) | Free VRAM | Peak junction | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen3.5-122B` (`IQ2_XXS`) | 23.6 tok/s | 30.3 tok/s | 28.8-30.4 tok/s | 255 ms (83 ms GPU) | 2,184-2,250 MiB | 66-76 C | [Historical only](../benchmarks/README.md#missing-runs) |
| `Swift-IQ4_XS` (35B) | 89.8 tok/s | 125.6 tok/s | 170.5 tok/s | 39.2 ms (229.6 tok/s) | 2,354 MiB | 83 C | [Historical only](../benchmarks/README.md#missing-runs) |
| `Ornith-1.5-35B` (`Q4_K_M`, `--validate` ON) | 97.6 tok/s | 114.6 tok/s | 130.4 tok/s | 38.9 ms | 2,349 MiB | 75 C | [Historical only](../benchmarks/README.md#missing-runs) |

On `Qwen3.5-122B`, all 10 `test_prefill --verify` cases (`rows=2..9`, `accepted=0`, partial, and full `accepted=8`) passed byte for byte (`exact=1`), and the 3-turn 1,533-token greedy run matched `--no-spec` byte for byte (`cmp`).

## 4. Uncapped OpenCode bug-fix comparison (35B `Swift` vs `llama.cpp`)

Single-run head-to-head on the same repository bug-fix task (fix streaming completion validation in `scripts/phase5.py`, add mocked HTTP regression tests in `tests/test_phase5.py`, and run `unittest`). All three runs used OpenCode 2.5.1, 262,144 context, 65,536 max output, `low` reasoning effort, no CPU quota, and no Vulkan validation layer. `llama.cpp` used its tuned `-ncmoe 12 -t 2` 262K preset.

| Metric | `rdna-infer` `IQ4_XS` (4-bit) | `rdna-infer` `IQ3_XXS` (3-bit) | `llama.cpp` `IQ3_XXS` (3-bit) | Evidence |
| --- | ---: | ---: | ---: | --- |
| Grader result | Pass (18/18 public, 2/2 hidden) | Pass (14/14 public, 2/2 hidden) | Pass (14/14 public, 2/2 hidden) | [JSON](../benchmarks/receipts/swift-opencode.json) |
| Cold server startup | 6.42 s | 6.41 s | 7.02 s | [JSON](../benchmarks/receipts/swift-opencode.json) |
| End-to-end wall time | 83.16 s | 112.48 s | 157.52 s | [JSON](../benchmarks/receipts/swift-opencode.json) |
| Generated tokens / turns | 5,265 tok (7 turns) | 9,310 tok (11 turns) | 4,629 tok (10 turns) | [JSON](../benchmarks/receipts/swift-opencode.json) |
| 10.7K file read (second request TTFT) | 12.20 s | 8.26 s (1,326 tok/s) | 10.70 s (999 tok/s) | [JSON](../benchmarks/receipts/swift-opencode.json) |
| Median decode across all turns | 81.7 tok/s | 102.3 tok/s | 33.6 tok/s | [JSON](../benchmarks/receipts/swift-opencode.json) |
| Decode range across all turns | 77.6–86.9 tok/s | 98.6–103.6 tok/s | 32.9–33.9 tok/s | [JSON](../benchmarks/receipts/swift-opencode.json) |
| Peak GPU junction / CPU `Tctl` | 79 C / 58.0 C | 81 C / 54.2 C | 84 C / 69.6 C | [JSON](../benchmarks/receipts/swift-opencode.json) |
| Minimum free VRAM | 2,686 MiB | 2,690 MiB | 2,186 MiB | [JSON](../benchmarks/receipts/swift-opencode.json) |

`Swift-IQ4_XS` banks are 16.25 GiB, slightly above Linux AMDGPU's default 15.62 GiB GTT cap on 32 GiB RAM. `rdna-infer` pins the overflow layers in VRAM automatically so no kernel boot parameters are needed.

## 5. Matched Terminal-Bench 2.1 accuracy and wait-time comparison (35B vs 122B)

Five tasks from [Terminal-Bench 2.1](https://github.com/harbor-framework/terminal-bench-2-1/tree/12b7565679ce5006230b820666353673a133db93) (seed `20261216`) run with OpenCode 2.5.1 in isolated rootless containers on `build/rdna-infer` (`temp=1.0`, `--chunk 512`, `COMPUTE`, no Vulkan validation layer, `0` thermal trips across all 15 runs). Nine results came from the earlier 600-second runs. The other six used no agent time limit. The harness kept the repetition, stall and thermal guards. The receipt records the limit for each run and reports zero for uncapped tasks.

| Task (grader checks) | `Swift-35B (IQ4_XS)` | `Ornith-1.5-35B (Q4_K_M)` | `Qwen3.5-122B (IQ2_XXS)` | Evidence |
| --- | --- | --- | --- | --- |
| `fix-git` (2) | **Pass** 2/2 (52 s, 10 t, 86 tok/s) | **Pass** 2/2 (97 s, 16 t, 89 tok/s) | **Pass** 2/2 (150 s, 12 t, 21 tok/s) | [JSON](../benchmarks/receipts/terminal-bench.json) |
| `sanitize-git-repo` (3) | **Pass** 3/3 (80 s, 12 t, 96 tok/s) | **Pass** 3/3 (357 s, 19 t, 61 tok/s) | **Pass** 3/3 (584 s, 17 t, 21 tok/s) | [JSON](../benchmarks/receipts/terminal-bench.json) |
| `largest-eigenval` (3) | **Pass** 3/3 (149 s, 10 t, 86 tok/s) | Spiral (turns) 0/3 (4,594 s, 120 t, 54 tok/s) | **Pass** 3/3 (2,018 s, 75 t, 21 tok/s) | [JSON](../benchmarks/receipts/terminal-bench.json) |
| `custom-memory-heap-crash` (6) | **Pass** 6/6 (533 s, 24 t, 84 tok/s) | **Pass** 6/6 (325 s, 22 t, 77 tok/s) | Fail 4/6 (1,399 s, 51 t, 23 tok/s) | [JSON](../benchmarks/receipts/terminal-bench.json) |
| `db-wal-recovery` (7) | Fail 0/7 (418 s, 21 t, 86 tok/s) | Stall 5/7 (2,482 s, 31 t, 54 tok/s) | Spiral (think) 5/7 (1,627 s, 68 t, 24 tok/s) | [JSON](../benchmarks/receipts/terminal-bench.json) |
| **Tasks passed** | **4 / 5** | **3 / 5** | **3 / 5** | [JSON](../benchmarks/receipts/terminal-bench.json) |
| **Checks passed** | **14 / 21 (66.7%)** | **16 / 21 (76.2%)** | **17 / 21 (81.0%)** | [JSON](../benchmarks/receipts/terminal-bench.json) |
| **Avg time on solved tasks** | **203.3 s (3.4 min)** | **259.6 s (4.3 min)** | **917.3 s (15.3 min)** | [JSON](../benchmarks/receipts/terminal-bench.json) |
| **Total agent time (5 tasks)** | **1,231 s (20.5 min)** | **7,855 s (130.9 min)** | **5,778 s (96.3 min)** | [JSON](../benchmarks/receipts/terminal-bench.json) |
| **Weighted decode (peak)** | **85.5 tok/s** (120.7) | **56.4 tok/s** (125.7) | **22.4 tok/s** (26.1) | [JSON](../benchmarks/receipts/terminal-bench.json) |
| **Peak GPU / min free VRAM** | 91 C / 2,797 MiB | 99 C / 2,405 MiB | 93 C / 2,194 MiB | [JSON](../benchmarks/receipts/terminal-bench.json) |

Across these five tasks, `Qwen3.5-122B (IQ2_XXS)` earned the highest partial-check score (17/21 vs 16/21 for `Ornith` and 14/21 for `Swift`), including solving `largest-eigenval` in 33.6 minutes and passing 5/7 checks on `db-wal-recovery` where `Swift` scored 0/7. On full task solves, 4-bit `Swift-35B (IQ4_XS)` still finished ahead (4/5 vs 3/5) while taking 4.5x less time per solved task (3.4 min vs 15.3 min) and 4.7x less total time across the suite. For interactive coding on a 16 GB card, 4-bit 35B models remain the practical default; 2-bit 122B trades a 4-5x longer wait for modestly higher check completion on harder debugging tasks.

## 6. Controlled `Swift-IQ3_XXS` probe medians (`vk_slice`, power profile `auto`)

Three fresh processes each measured cold prefill and the cached edit. Each decode log records one cold pass followed by two warm passes. The table shows warm tokens divided by the sum of step times for each pass. All probes used `Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` with `Q8_0` lookup (`amdgpu` power profile `auto`, `1000 MHz` MCLK):

| Workload | `rdna-infer` | `llama.cpp` (Vulkan) | Speedup | Min free VRAM | Peak junction | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Cold 16K prefill (16,384 tok, chunk 256) | 12.32 s (1,330 tok/s) | 17.78 s (921 tok/s) | 1.44x | 2,227 MiB | 86-89 C | [JSON](../benchmarks/receipts/swift-probes.json) |
| Prefix-cached edit TTFT (4,083 tail tok after 12,301) | 3.49 s (3.44 s prefill, 1,186 tok/s) | 4.38 s (932 tok/s) | 1.25x | 2,241 MiB | 85-88 C | [JSON](../benchmarks/receipts/swift-probes.json) |
| Decode at 16K context | 97.6 tok/s | 29.4 tok/s | ~3.3x | 2,559 MiB | 73 C | [JSON](../benchmarks/receipts/swift-probes.json) |
| Decode at 128K context | 90.8–90.9 tok/s | - | - | 2,551 MiB | 72 C | [JSON](../benchmarks/receipts/swift-probes.json) |
