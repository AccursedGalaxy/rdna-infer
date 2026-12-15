# Status: `rdna-infer`

- state: Phase 1c matched all 7,946,240 raw FP32 logits from Swift over 32 greedy steps on the RX 6800 XT. Forced eviction and warm replay also matched. The four-layer regression and all ten SPIR-V checks passed. Validation errors, nonfinite values, spills and scratch bytes were zero.
- timing: Three fresh processes averaged 77.38 tok/s cold (12.92 ms) and 103.89 tok/s warm (9.63 ms, 9.87 ms p95) with one submission per step. The warm runs repeated the same sequence from a 13-token checkpoint with 100% expert hits. The three timed runs left at least 4,843 MiB free. See `runs/phase1c-perf/REPORT.md` for commands, component timings and limits.
- depth: Ten synthetic 256K histories took 4.23 ms including 0.376 ms for selection. All 2,048 row IDs and 4,096 attention outputs matched at each tested depth.
- next: Verify full-model decode on real deep checkpoints with distinct KV rows and continuing misses. Test MTP-4 rollback and matched cold and edited 16K requests before claiming 2× over stock.
- hooks: `.githooks/commit-msg`
