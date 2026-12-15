# rdna-infer

Bare-metal C++20 Vulkan inference engine for consumer AMD GPUs (RDNA 2/3/4 and handhelds), targeting large Mixture-of-Experts models at long context (128K–256K) on 16 GB VRAM cards.

No `ggml`, no GGUF runtime loader, and no ROCm dependency. The engine uses the Vulkan C API directly with offline GPU-packed weight slabs, zero-copy `VK_EXT_external_memory_host` DMA, per-expert VRAM LRU caching, host-resident sparse KV history, and SPIR-V shaders tuned against Mesa RADV ACO disassembly.

## Current status

Early bring-up (Phase 0). Reference target: Qwen4-35B-A3B (`IQ3_XXS` + Q8 n-gram lookup) on an AMD Radeon RX 6800 XT (16 GB VRAM, Mesa RADV 26.2.5, PCIe 4.0 x16).

Measured zero-copy DMA probe (`probes/vk_dma_probe.cpp`):
- `4 MiB` (4 chunks, warm decode miss): `0.252 ms` (`16.64 GB/s`)
- `8 MiB` (8 chunks, p95 decode miss): `0.408 ms` (`20.55 GB/s`)
- `130 MiB` (104 chunks): `5.093 ms` (`26.77 GB/s`, `27.28 GB/s` sustained slope + `~95 us` fixed overhead)

## Build

Requires CMake 3.20+, a C++20 compiler, Vulkan headers/loader, and `glslc`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
./scripts/safe_gpu_run.sh --timeout 30 --max-junction 95 --cooldown 2 -- ./build/vk_dma_probe
```
