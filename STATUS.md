# Status: `rdna-infer`

- state: Phase 1b matched Swift on the RX 6800 XT for 32 greedy steps from a 13-token checkpoint. The 40-layer engine computed its own final mixer. All 7,946,240 raw FP32 logits matched, including under forced eviction. Validation errors and nonfinite counts were zero. The four-layer regression passed.
- timing: Three unvalidated runs averaged 24.43 tok/s (40.93 ms) starting empty and 57.40 tok/s (17.42 ms) repeating the same sequence with 100% cache hits. Timed runs left at least 4,850 MiB free. The warm mean missed the 58.8 tok/s target. See `runs/phase1b/REPORT.md` for the timings, hashes and commands.
- depth: An isolated test with repeated Q8 rows took 53.95 ms across ten histories at 256K. Selection took 43.53 ms. Full-model long-context parity remains untested.
- next: Reduce router waits and cold import costs, parallelize pool selection and verify real deep checkpoints. Test MTP-4 rollback and matched cold and edited 16K requests before claiming 2×.
- hooks: `.githooks/commit-msg`
