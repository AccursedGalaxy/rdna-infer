# Status: `rdna-infer`

- state: Phase 1a passed on the RX 6800 XT at decode position 13. Both Swift captures matched across 254 files. The live layer 0 and 37 expert checks matched all 47,104 FP32 values per bank.
- summary: Layers 0 through 3 matched 2,233,927 FP32 values, all 32 route ranks, 14 selected rows and 15,232 KV bytes. The independent Q6_K head matched all 248,320 logits from Swift's captured `result_norm`. Validation errors and nonfinite counts were zero.
- timing: Five processes replayed one position with validation enabled. Median wall time was 260.97 ms for four layers with 32 cold misses and 27.25 MiB transferred. The range was 169.11 to 341.62 ms. See `runs/phase1a/REPORT.md` for telemetry, ACO and commands.
- next: Phase 1b. Extend the schedule to 40 layers and verify logits from the engine's own final mixer. Test cache reuse, eviction, 128K and 256K host KV, and MTP-4 before comparing end-to-end throughput.
- hooks: `.githooks/commit-msg`
