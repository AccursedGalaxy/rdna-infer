# Context: `rdna-infer`

See [daily coding notes](docs/daily-coding.md) for the 122B measurements, GPU ownership rules, coding reliability checks and competitor comparisons.

Before quoting Phase 6 timings, read the [Strata comparison limits](docs/daily-coding.md#strata-on-the-rx-6800-xt). The controlled OpenCode trials capped each server at 60% of one CPU core. Strata attempted zero drafts. Its uncapped trial ended at the CPU temperature limit.

## Goal
Build a small, ruthless, bare-metal Vulkan inference engine in C++20 (zero `ggml`, direct Vulkan C API, offline GPU-packed weights, hand-tuned SPIR-V verified against Mesa RADV ACO ISA) that delivers >2x real decode throughput (and major end-to-end gains) over stock `llama.cpp` for large MoE coding models on consumer 16 GB AMD GPUs at 128K–256K context.

## Architecture Pillars
1. **Zero-copy host-to-VRAM expert streaming (`VK_EXT_external_memory_host`):** Stream cold experts directly from 4 KiB-aligned host RAM over async `QF 1` queues (~27.28 GB/s measured on PCIe 4.0 x16) without CPU staging copies.
2. **Per-expert VRAM LRU pool:** Replace static whole-layer CPU offload (`-ncmoe`) with a unified per-expert VRAM cache across all 40 layers (~98.8–99.2% warm byte hit rate on recorded traces, ~3–4 MiB/step misses).
3. **GPU-native packed weight slabs:** Offline converter packs gate+up per expert into contiguous Wave32-coalesced stripes with zero GGUF runtime overhead.
4. **First-class Host-RAM sparse KV:** Keep full QSA KV history in host RAM while gathering only selected rows per step, freeing ~1.8 GiB VRAM at 256K.
5. **ACO-guided fused kernels:** Inspect `RADV_DEBUG=shaders` disassembly for every core shader (Wave32 occupancy, `v_dot4_i32_i8`, LDS bank conflicts, scratch spills).

## Milestones
- **Phase 0 (Kill-Switches):** Freeze reference Swift inputs/outputs; prove exact GPU expert parity and async `QF 1` compute/DMA overlap under the 17.01 ms/step 256K decode budget.
- **Phase 1a (4-Layer Vertical Slice):** Standalone C++20 binary executing 3 GDN + 1 QSA real layers with packed slabs, GPU LRU, and exact logit comparison.
- **Phase 1b (40-Layer Engine):** Full 40-layer schedule, 128K/256K host-KV, MTP-4 verification, exact 248,320-logit parity, and matched end-to-end benchmarks against `llama.cpp`.
