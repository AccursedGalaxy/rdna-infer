# Status: `rdna-infer`

- state: Initialized standalone C++20 bare-metal Vulkan inference repo targeting consumer AMD GPUs (starting with RX 6800 XT / `gfx1030` and Qwen4-35B-A3B MoE). Live zero-copy `VK_EXT_external_memory_host` DMA probe verified at 27.28 GB/s sustained (`0.252 ms` for 4 MiB warm expert miss, `5.093 ms` for 130 MiB).
- summary: Bare-metal, zero-`ggml` Vulkan inference engine built for consumer AMD GPUs (RDNA 2/3/4 and handhelds) using GPU-native packed weights, per-expert VRAM LRU caching, zero-copy host DMA, and ACO-tuned SPIR-V kernels.
- next: Phase 0 + Kill-Switch 1 & 2 — build the offline GGUF-to-packed-slab converter for one real 4-layer Qwen4 group (3 GDN + 1 QSA), capture reference activations/logits from the pinned Swift build, and prove GPU-vs-reference expert parity + async `QF 1` compute/DMA overlap under the 17.01 ms decode budget.
- hooks: `.githooks/commit-msg`
