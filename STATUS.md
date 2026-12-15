# Status: `rdna-infer`

- state: Phase 1d matched Swift on all four Block 40 drafts, every forced rejection depth and all 15,892,480 accepted logits over 64 tokens. The shorter 32-token run, greedy, eviction, four-layer and QSA checks passed. All 11 SPIR-V modules validated. Validation errors, nonfinite values, spills and scratch bytes were zero.
- timing: Keep single-token decode as the default. MTP-4 averaged 53.45 tok/s cold and 69.78 warm over 64 tokens on the RX 6800 XT. At 32 tokens it reached 51.54 cold and 68.78 warm. Single-token decode measured 74.43 cold and 101.03 warm against 74.11 and 100.91 for the original Phase 1c binary in the same session. MTP timings left at least 3,230 MiB free. See `runs/phase1d-mtp4/REPORT.md`.
- depth: Ten synthetic 256K histories took 4.23 ms including 0.376 ms for selection. All 2,048 row IDs and 4,096 attention outputs matched at each tested depth.
- next: Profile the 29.92 ms warm five-position verifier by kernel and measure distinct expert requests per layer. At 2.37 emitted tokens per round, matching the published 103.89 tok/s takes 22.82 ms for the entire round. Real deep checkpoints and matched 16K requests remain open.
- hooks: `.githooks/commit-msg`
