# Status: `rdna-infer`

- state: Phase 0 expert probes passed on the RX 6800 XT with RADV 26.2.5. Layer 0 (IQ2_XXS and IQ3_S) and layer 37 (IQ3_XXS) round-tripped exactly. The Wave32 kernel matched all 57,344 FP32 fixture values with zero validation errors, nonfinite values or register spills.
- summary: Two QF 1 queues overlapped imported host copies with expert compute. The 40-layer trace replay averaged 7.49 ms warm and 9.46 ms from an empty cache. The slower first cold step took 16.74 ms against a 17.01 ms budget. The replay reuses layer 37 with known routes and a fixed input. Full decode speed remains unmeasured. Local evidence lives in `runs/phase0/REPORT.md`.
- next: Capture Swift activations and logits at the pinned CPU and GPU placements. Check the weighted expert sum and downstream logits, then measure late routing with real history traffic before committing to the four-layer slice.
- hooks: `.githooks/commit-msg`
