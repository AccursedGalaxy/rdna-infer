# Benchmark receipts

The [results](../docs/BENCHMARKS.md) link to JSON files grouped by workload. Each file follows [receipt.schema.json](receipt.schema.json). Each run includes its command as an argument array, hardware and model settings, device-wide memory and temperatures, hashes of the source records and the measured turns. Hashes identify the local inputs. The published receipts omit prompt text, generated code, credentials and private paths.

| Workload | What the logs establish |
| --- | --- |
| [Qwen3.5-122B coding chat](receipts/qwen35-122b-chat.json) | Take the median of `client_decode_tok_s` for `rdna-nospec-uring` and `llama-cache-6144`. Sum `client_total_s` for the conversation. The warm startup figure comes from the separate `rdna-nospec` run. |
| [Qwen3.5-122B long prompt](receipts/qwen35-122b-122k.json) | CLI times for both turns. The [run record](../docs/daily-coding.md) identifies the change as `9ebc26a`. The binary hash identifies the measured build. |
| [Swift OpenCode](receipts/swift-opencode.json) | Median of the server's `decode_tok_s` across all turns. The file read is the second request. `client_ttft_s` includes more than server prefill. The grader's `task_commit_sha` identifies the bug-fix checkout. The server build SHA and power profile are unknown. |
| [Terminal-Bench 2.1](receipts/terminal-bench.json) | Each model has five task records. Weight each task's decode rate by generated tokens. Nine tasks finished within the original 600-second limit. Six have `limit_seconds=0` for no agent time limit. |
| [Swift probes](receipts/swift-probes.json) | Median of three processes for prefill and edit. For decode, divide tokens by summed step time in seconds for each warm pass after the first. The historical probe executable was named `rdna-infer`. The current target is `vk_slice`. |

## Reading the fields

- `commit_sha` is null when the log and accompanying records cannot identify the measured build. This applies to the native chat servers, the native OpenCode runs, Terminal-Bench and the historical probes. A checkout timestamp alone cannot establish a binary's revision.
- `context_tokens` is the configured context limit, or the input depth for a standalone probe. `prompt_tokens` includes the cached prefix. `prefill_tokens` counts newly evaluated input. The older server logs report decode rate without elapsed time, so `decode_ms` is null. Client streaming times are recorded separately. Prefill-only and decode-only probes omit the other phase.
- `min_free_vram_mib` and `peak_vram_mib` use the guard's byte counters when available. For server logs that end at shutdown without a final summary, they use the lowest sampled free MiB and its complement. The historical llama.cpp probe uses device memory samples. Memory peaks are sampled, so transient spikes can be missed.
- Commands preserve the recorded flags. `$REFERENCE`, `$KEY_FILE` and `$PROMPTS` stand for local paths. Old fixture paths and historical executables may no longer exist. The command records describe the run and are not shell scripts.

## Missing runs

The 16K needle retrieval, Ornith 4K run and the three code-edit rows (Qwen3.5-122B, Swift IQ4_XS and Ornith Q4_K_M) have historical summaries but no matching raw logs with the reported timings. A new guarded run would produce a new measurement. The same applies if a complete build SHA or raw server decode duration is needed for an older partial record.

## Export a CLI run

Start with a clean build of a known commit and a compatible packed model. [Check the driver and sensors](../docs/AGENT_SETUP.md#check-the-gpu-before-packing) and validate correctness before timing. Use the actual host, model and clock values. This example assumes the reference machine, the COMPUTE profile and a relative bundle path.

```bash
revision=$(git rev-parse HEAD)
cmd=(./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 --
     ./build/rdna-infer run "$BUNDLE" --ctx 4096 --chunk 512 --vram-reserve-mb 2500
     --temp 0 --no-think --max-tokens 64 --stats -p "Write a C function that returns the larger of two integers.")
"${cmd[@]}" 2>run.log &&
python3 tools/benchmark_receipt.py --log run.log --commit "$revision" --workload "Short C prompt" \
  --gpu "AMD Radeon RX 6800 XT" --mesa 26.2.5-arch1.1 --power-profile COMPUTE --mclk-mhz 1000 \
  --cpu "AMD Ryzen 7 5800X" --ram-gib 32 --nvme "Samsung 980 PRO 1 TB" \
  --model Qwen3.5-122B-A10B --quant IQ2_XXS -- "${cmd[@]}" > receipt.json
```

The Python helper reads one completed guard log offline. It records the arguments you supply, including inline prompts. Use public inputs or interactive stdin and review the JSON before sharing. A successful export checks the log format and VRAM floor. Correctness checks and hardware metadata still need independent verification.
