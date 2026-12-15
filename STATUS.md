# Status: `rdna-infer`

- state: Phase 1a stopped during the first deep graph allocation. The guard recorded a 54°C junction peak but omitted the trip reason and other peaks. No live tensors or logits were saved. The probe now reserves one output as in pinned deep. The guard now reports which check failed.
- summary: On Phase 0 inputs, the Wave32 CPU reference differed from the pinned layer 0 CPU dots in all 24,576 values. Q8_K rounding, eight integer partial sums and fused accumulation reproduced every bit. The capture probe and Vulkan bridge build. Live parity, Vulkan validation and ACO inspection remain open. See `runs/phase1a/REPORT.md` and the earlier replay in `runs/phase0/REPORT.md`.
- next: Review the guard stop before a fresh single-output pilot. Check device-wide reserve and temperatures, then compare two full captures with the boundary-only and uninstrumented runs. Verify layers 0 and 37 through the weighted sum before starting Stage B.
- hooks: `.githooks/commit-msg`
