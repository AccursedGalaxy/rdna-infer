# Context: `rdna-infer`

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full system design, [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for verified single-GPU measurements, and [docs/daily-coding.md](docs/daily-coding.md) for daily coding notes, GPU ownership rules, and competitor comparison limits.

Before quoting Phase 6 Strata timings, read the [Strata comparison limits](docs/daily-coding.md#strata-on-the-rx-6800-xt). The controlled OpenCode trials capped each server at 60% of one CPU core, Strata attempted zero drafts, and its uncapped trial stopped at the CPU temperature limit.

## Goal
Personal bare-metal Vulkan lab inference engine in C++20 and GLSL (no `ggml`, no runtime GGUF loader, no ROCm) tuned specifically for one Linux machine: a single 16 GB AMD RX 6800 XT (`gfx1030`), 32 GB RAM, and NVMe on Mesa RADV. Runs 35B to 122B Mixture-of-Experts coding models at 16K to 256K context with bit-exact greedy parity and at least 2,048 MiB of free device-wide VRAM. General-purpose Vulkan optimization work lives in `vk-evolve`.

## Architecture Pillars
1. **Offline GPU-aligned weight slabs (`tools/pack_slab.py`):** Pack dense and per-layer routed experts (`bank0..bankN.slab`) into 4 KiB-aligned, Wave32-coalesced stripes so startup skips GGUF parsing and repacking.
2. **Automatic GTT streaming & Zero-D2H 3-tier SLRU (`src/tiered_cache.hpp`, `src/io_uring_reader.hpp`):** Stream directly from `HOST_CACHED` GTT when banks fit, auto-pin overflow layers when slightly over Linux's 15.62 GiB GTT cap, or switch to a `VRAM L1 -> RAM/GTT L2 -> NVMe L3 (io_uring)` cache with zero device-to-host evictions (`d2h=0`).
3. **Dual-horizon residual-guided prefetch (`src/route_prefetch.hpp`):** Run a side-effect-free router pass (`router` op 2) to prefetch `L+1` experts over PCIe and `L+2` experts from NVMe ahead of execution.
4. **Adaptive-K exact n-gram self-speculation (`src/ngram_draft.hpp`, `src/spec_decode.hpp`):** Draft from prompt/history suffixes with zero extra weights, verify in one batched pass, and roll back GDN/QSA state without extra forward passes.
5. **Host-resident KV & ACO-verified shaders (`shaders/`):** Keep KV history in host RAM, borrow expanded-KV VRAM during 122B long-context prefill, and verify every GLSL kernel against `VK_LAYER_KHRONOS_validation` and Mesa RADV ACO disassembly (`0` spills, `0` scratch bytes).

## Current Scope & Focus
- **Shipped (v0.3.0):** `nemochonk` (`NemoChonk-Nano-95B-A7B-Preview`, `UD-IQ2_XXS` and streamed `UD-Q4_K_XL` MXFP4 + optional Block 40 MTP), `qwen4exp` (`Swift-Qwen4-35B-A3B`), and `qwen35moe` (`Ornith-1.5-35B`, `Qwen3.5-122B-A10B`); native Vulkan vision (`qwen3vl_merger` ViT + 3D M-RoPE + multimodal `PrefixCache` with 0 MiB permanent VRAM) for `qwen4exp`/`qwen35moe`; routed expert quants `IQ1_S`/`IQ2_XXS`/`IQ3_XXS`/`IQ3_S`/`IQ4_XS`/`Q4_K`/`Q6_K`/`MXFP4`; CLI (`rdna-infer run`), OpenAI HTTP/SSE server (`rdna-infer serve`), and OpenCode launcher (`scripts/opencode_rdna.py`).
- **Focus:** Optimize daily local coding speed and quality on this RX 6800 XT host and add architectures that earn a spot in the local workflow.
- **Deferred (out of scope for now):** Multi-GPU portability (RDNA3/4, NVIDIA/Intel fallbacks) and general-audience release packaging. `vk-evolve` is the public-facing project for general Vulkan speedups.
