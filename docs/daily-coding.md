# Daily coding on a 16 GB Radeon

Evidence through 2026-12-18, commit `9ebc26a`. The local measurements use one RX 6800 XT, a Ryzen 7 5800X, 32 GiB DDR4 and NVMe storage.

Use Swift 35B for quick edits. Try Qwen3.5-122B for supervised review and questions that need a large working set. Keep a session warm when possible. We still need a matched coding trial to establish whether the larger model solves more tasks.

## What the 122B run established

The engine ran Qwen3.5-122B-A10B UD-IQ2_XXS with a 147,456-token context. Prompt processing borrowed 905 expert slots from the buffer that holds expanded attention history during generation. The engine dropped those entries before rebuilding history.

| Same two-turn coding prompt, thinking off | Before (`4e4d999`) | After (`9ebc26a`) |
|---|---:|---:|
| Process 121,829 tokens from cold | 943.58 s | 874.16 s |
| Prompt throughput | 129.11 tok/s | 139.37 tok/s |
| Process 65 new tokens after reusing 122,771 | 1.86 s | 1.87 s |
| Generate first reply | 16.47 tok/s | 16.27 tok/s |
| Generate second reply | 17.74 tok/s | 17.70 tok/s |
| Expert reads from disk across both turns | 361,843 | 268,605 |
| Permanent GPU / host cache slots | 2,080 / 7,884 | 2,072 / 7,770 |

One run per build saved 69.42 seconds on the cold prompt. Both replies matched byte for byte. The small generation differences need repeat runs to interpret. Earlier short coding turns reached 23–30 tok/s. At 122K, allow about a minute per 1,000 output tokens after prompt processing.

The pinned 4K state and logits, ten draft cases and a prefill/decode/prefill split matched exactly. Replaying a separate 121,827-token prefix matched 38,489,600 recomputed logits. Validation reported zero errors and no nonfinite values. These checks cover engine fidelity.

The coding exercise exposed a separate problem. The model retrieved all three planted identifiers and explained the bugs, which the prompt marked in comments. It fixed the mutex and alignment issues. Both headers compiled but defined `VK_ACCESS_TRANSFER_WRITE_BIT` as `0x8`. The generated tests passed because they compared against the same invented value. An independent assertion against the installed Vulkan header failed on both answers (`0x1000`). A thinking-enabled attempt reached its 3,072-token limit without a final answer.

For changes involving concurrency, numeric formats or Vulkan, check the patch against independent tests and the actual headers. Use the existing parity checks before accepting a performance gain. Reliability across full-day 122B tool sessions remains unmeasured.

## Running tools while the model is loaded

GPU memory stays allocated while the model waits for tools. Compute demand can fall during that wait. Linux reports [VRAM usage](https://docs.kernel.org/gpu/amdgpu/driver-misc.html) and [GPU activity](https://docs.kernel.org/gpu/amdgpu/thermal.html) separately.

The full run peaked at 13,941 MiB device-wide VRAM, 96°C junction and 68.6°C CPU. Minimum free VRAM was 2,426 MiB, only 378 MiB above the guard's 2,048 MiB floor. The engine's own 2,304 MiB reserve left about 122 MiB of margin at that low point. Host expert caches alone used 12,085 MiB of GTT and 7,400 MiB of ordinary RAM. The run used COMPUTE, automatic power management, 1,000 MHz memory and Mesa 26.2.5.

| Work | Operating practice |
|---|---|
| Git, search, syntax checks, CPU unit tests | Keep the model loaded. Confirm the test suite uses CPU only. |
| C++ builds and memory-heavy tests | Use one or two build workers. Check available RAM and CPU temperature. Defer large jobs if memory is tight. |
| Vulkan tests, profiling, benchmarks, another model | Stop the server, confirm GPU ownership has been released, then run one job through [the guard](../scripts/safe_gpu_run.sh). Closing the client can leave the daemon warm for 15 minutes. |

The [launcher](../scripts/opencode_rdna.py) wraps the inference server. Its client and shell commands run separately. The guard's [advisory lock](https://man7.org/linux/man-pages/man2/flock.2.html) excludes other cooperating jobs. An unguarded child can still open the GPU. The guard checks sensors and free VRAM roughly every 20 ms and can kill its own process group. A separate tool can keep running. A temperature check cannot prevent a [power supply overcurrent shutdown](https://www.intel.com/content/dam/www/public/us/en/documents/design-guides/resellers-power-supply-design-guide-changes.pdf#page=28).

The proposed launcher change would restrict GPU device access for the client and its descendants while keeping loopback access to the server. It would also bound build parallelism and RAM use. For GPU tests, the launcher would save the session, unload inference, run the guarded test, collect results and restore the session. Test ownership and failure recovery with CPU fixtures first. A saved engine prefix alone does not establish that the launcher can resume a live session.

## Competitors and limits of the evidence

The strongest local comparison is a [Swift 35B IQ3 OpenCode bug fix](../README.md#uncapped-opencode-comparison-vs-llamacpp). Both engines passed 14 public and two hidden checks. In one uncapped run, rdna-infer took 112.48 seconds and llama.cpp took 157.52. A separate ten-task Swift pilot capped each server at 60% of one CPU core and allowed 256 output tokens. rdna-infer and llama.cpp each solved three tasks, Strata solved two. That cap penalizes CPU-heavy engines. Neither trial establishes a 122B coding advantage.

The older local 122B llama.cpp Vulkan run reached 4.64 tok/s with `-c 4096 -ncmoe 37 -ngl 99 -fa on -t 8`. On a matched 3-turn 4.4K coding prompt (`ctx=16384`, `temp=0`, `max_tokens=256`, thinking off, `COMPUTE`, Mesa 26.2.5), current [upstream llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) (`9a0a0c9`) with `-cmoe --moe-cache-mib 6144` (or `-np 1 --moe-cache-mib 7168`) reached **11.39–12.66 tok/s** decode and **122–125 tok/s** cold prefill (`110.23–111.56 s` total, `2,861–3,440 MiB` min free VRAM; `--moe-cache-cpu-share 0.5` was slower at `7.31–10.24 tok/s`). On the same prompt, `rdna-infer --no-spec` reached **22.63–25.08 tok/s** decode and **169 tok/s** cold prefill (`60.53 s` total, **1.82×** faster end-to-end, `2,359 MiB` min free VRAM); default self-spec took `62.53 s` (`21.94–24.51 tok/s`). Local logs are in `runs/bench-122b-vs-llama/`.

| Published Qwen3.5-122B result | System and precision | Generation |
|---|---|---:|
| [moe-cache, result 64](https://github.com/IbrahimSiddiqui007/moe-cache/blob/main/docs/results/archive/results-windows-desktop.md#result-64-long-context-on-the-windows-pc-64k-and-128k-on-flash-next-q2_0-the-122b-and-qwen36) | RX 9070 XT 16 GB, 7950X, 32 GB DDR5, Windows, IQ2_XXS | 15.54 tok/s at 4K and 11.27 at 130.6K with the 128K setting |
| [XTLLM](https://github.com/opktunme/XTLLM) | RX 6700 XT 12 GB, 32 GiB system profile, Q4, 23 timed transitions | 4.38 tok/s |
| [MoE-Direct](https://github.com/tmxkzm1925-max/MoE-Direct) | RTX 5080, 32 GB RAM, Gen5 NVMe, Q4_K_M | 5.59–5.69 tok/s |
| [llama.cpp Vulkan field report](https://github.com/ggml-org/llama.cpp/discussions/31839) | Strix Halo, 128 GB unified memory, IQ4_XS | 23.1–23.6 tok/s |
| [KTransformers benchmark](https://github.com/kvcache-ai/ktransformers/issues/1914) | RTX 5090, EPYC host, FP8, single GPU configuration | 22.1–24.4 tok/s through 4K |

The separate moe-cache plugin provides the closest comparison by precision and memory capacity. It processed appended chunks at 176–215 tok/s and generated 128 greedy tokens at each depth. Our full prompt averaged 139.37 tok/s and our longer replies generated faster. Hardware, OS, cache state and prompt schedules differ. No same-machine ranking follows from those numbers.

### Strata on the RX 6800 XT

Use the December 16 OpenCode results to judge how Strata served Swift under our background workload. They cannot establish a speedup over tuned Strata. The local pack omitted the multi-token prediction (MTP) block. Despite `--spec 2`, the streaming and replay logs recorded zero draft attempts.

| Setting | Local OpenCode trials | [Community benchmark, issue 8438](https://github.com/Niko1221/Strata/issues/8438) |
|---|---|---|
| Engine and model | Strata 0.1.81, Swift IQ3_XXS | Strata 0.1.74.1, Unsloth Qwen4 IQ3_XXS or Q4_K_XL |
| Prompt chunk and KV precision | 256 tokens, INT8 | 8,192 tokens, FP16 |
| VRAM reserve and expert misses | 3,072 MiB, GPU handles all misses | 512 MiB, CPU and GPU share misses |
| Host | 32 GiB RAM, one pool worker | 60.7 GiB RAM, 32 GiB process limit for IQ3 |
| Workload | OpenCode tool calls, low reasoning effort | Two runs per shape, temperature zero, reasoning off, MTP enabled |

With the server limited to 60% of one CPU core, Strata generated 17.6–18.6 tok/s on the streaming fix and 16–23 tok/s on the replay. Reading 10,690 new prompt tokens took 55.25 s. Without the quota, Strata reported 53.3 tok/s for one 78-token response. The guard stopped the second prompt at 85°C CPU. The uncapped run gives no sustained rate.

The community tester reported 106 tok/s on IQ3 with 95.1% draft acceptance and 102.2 tok/s on Q4 with 92.7% acceptance. The 1,891 tok/s prompt result was Q4 at 4.6K input tokens. IQ3 reached 1,275 tok/s at that depth. These runs differ in several settings at once, so the gap cannot be attributed to any one of them.

For a direct comparison, match the weights, prompts, sampling and resource limits. Report draft attempts and acceptance alongside prompt time, generation speed and time to a correct patch. Keep the project's thermal and VRAM limits in place. Local evidence is in `runs/phase6/opencode/` under `DEEP.md`, `COMPARISON.md`, `COMPUTE.md` and `build-audit.md`.

## What to measure next

1. Verify client isolation, CPU-only tools and exclusive GPU ownership before allowing unattended builds.
2. Compare current llama.cpp Vulkan and the moe-cache plugin on the same host. Match weights, prompt bytes, thinking mode, context, output budget and cache state. Record actual placement, memory use, versions and commands. Separate cold prefill, warm edits and generation. Include a run without speculative decoding.
3. Give Swift and the 122B model the same ten real repository tasks in disposable checkouts. Grade independent tests, regressions, tool failures, first-pass success, repairs and elapsed time to a correct patch.
4. Investigate long prompt throughput, then compare draft caps of four and eight on identical replies. Measure energy per solved task. An older CPU-capped Swift replay averaged 202 W GPU power for rdna-infer, 103 W for Strata and 60 W for llama.cpp. All timed out and followed different tool paths. Those readings exclude system power and short transients.

Local evidence is under `runs/` and stays outside Git. See `kv-loan/commands.txt`, `kv-loan/validated.sha256`, `long-decode/check{1,2}.cpp`, `phase6/RESULTS.md` and `phase6/opencode/{UNCAPPED,COMPUTE}.md`. Preserve `long-decode/prefix.bin` for generation replay. Use the full CLI to measure cold prompt processing.
