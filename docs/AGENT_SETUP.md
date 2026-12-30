# Set up rdna-infer with a coding agent

> Read this guide and set up rdna-infer on my machine. Check what I already have, build it and run the CPU tests. Ask before changing system packages or downloading weights. If my hardware is compatible, help me run a short prompt and give me the exact command to use next time.

Run commands from the repository root or extracted release directory. Start with a full Git clone if possible. No model or GPU is needed to compile and run the CPU tests. Inference has been verified on one RX 6800 XT with Mesa RADV and 32 GiB of RAM. Other cards are tracked in [Issue #1](https://github.com/AccursedGalaxy/rdna-infer/issues/1).

## Check the host

```sh
uname -srm
cat /etc/os-release
free -h
df -h .
command -v cmake c++ glslc spirv-val python3
```

The build requires Linux. If using the binary archive, skip the build tools and CPU tests. Check `ldd -r build/rdna-infer` for missing libraries. Use the host's package manager to find the missing dependencies. Show the user the proposed changes before installing. Leave system drivers, clocks and power settings alone.

| Step | What to look for |
| --- | --- |
| Compile | CMake 3.20+, a C++20 compiler, Make or Ninja, Vulkan headers and loader, `liburing`, `libpng`, and `libjpeg` headers/libraries (optional `libwebp`) |
| Compile and validate shaders | `glslc` from shaderc and `spirv-val` from SPIRV-Tools, both with `SPV_VALVE_mixed_float_dot_product` support |
| Run offline tests | Python 3, Bash 5+, `flock`, `setsid`, Git for the historical benchmark tests, local loopback sockets |
| Run the first prompt | Mesa RADV, `vulkaninfo`, Khronos Vulkan validation layers, amdgpu VRAM counters |

## Build and test on CPU

If you installed the [Linux binary archive](../README.md#quick-start), skip compilation and CPU tests. Keep the `.spv` files next to `build/rdna-infer` and continue with the GPU check. The runtime needs no shader compiler.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rdna-infer test_phase4_cpu -j 2
./build/test_phase4_cpu
python3 -m unittest discover -s tests -p "test_*.py"
python3 -S tools/pack_slab.py --help
```

Keep the build directory in place. The executable loads its compiled shaders from there. Expect `Phase 4 CPU passed` and Python's `OK`. Four benchmark tests need Git history and can skip in an archive or shallow checkout. Report any skips. Stop on failure.

- If CMake cannot find `VK_VALVE_shader_mixed_float_dot_product`, update the Vulkan development headers. If `spirv-val` reports `Invalid capability operand: 6912`, update the shader tools. A working combination is Vulkan headers 1.4.363, shaderc 2026.4 and SPIRV-Tools 2026.4. Check `glslc --version` and `spirv-val --version`. Configure a fresh build directory after switching tools. Keep validation enabled.
- If a test cannot listen on localhost, check the sandbox's loopback permissions. These tests use mock servers and need no internet connection.

## Check the GPU before packing

For a CPU-only setup, stop here and report the build and test results. For inference, confirm that no other session owns the GPU.

```sh
vulkaninfo --summary
./build/rdna-infer --help
```

Check for an AMD device (`0x1002`) with `DRIVER_ID_MESA_RADV` and Vulkan 1.3 or later. NVIDIA and Intel cannot run this backend yet. If the device is unsupported, stop before downloading or packing weights. Give the user the exact blocker and the link to Issue #1.

The engine selects the first AMD RADV device. The Vulkan loader normally finds the driver. If the host needs `VK_DRIVER_FILES`, use the actual path to its RADV ICD JSON. A driver override alone cannot distinguish two AMD cards.

If needed, run `vulkaninfo` without `--summary` to check the device details. The engine requires Wave32 and Wave64 compute, subgroup shuffle and size control, two compute queues with 64-bit timestamps in queue family 1, `VK_EXT_external_memory_host` with 4 KiB imports and `VK_VALVE_shader_mixed_float_dot_product`.

On AMD CPU + AMD GPU Linux hosts, `scripts/safe_gpu_run.sh` is also available as an optional wrapper that enforces a wall-clock timeout, single-job lock, CPU `Tctl` / GPU `junction` temperature stops and a 2,048 MiB free VRAM floor.

## Use an existing bundle or pack once

Ask for a local model path and a destination. Set `BUNDLE` to the packed directory. If it already contains `manifest.json`, `tokenizer.bin`, `full.tsv` and `bank*.slab`, skip packing. Swift also needs `lookup.slab`.

For a new pack, use a fresh directory. Check free space on the destination filesystem for roughly another copy of the input weights, including any lookup file, plus room for alignment and expanded embeddings. Set `MODEL` to the GGUF path. Check its architecture and [supported quantizations](../README.md#supported-models--formats). Use a virtual environment for the packing dependencies.

```sh
python3 -m venv build/pack-env
build/pack-env/bin/python -m pip install gguf numpy
```

Choose **one** command. For Swift, set `LOOKUP` to the matching external n-gram GGUF.

```sh
# nemochonk (NemoChonk-Nano-95B UD-IQ2_XXS, single GGUF)
build/pack-env/bin/python tools/pack_slab.py "$MODEL" "$BUNDLE" --full

# nemochonk (NemoChonk-Nano-95B UD-Q4_K_XL, two-shard GGUF + optional MTP sidecar)
build/pack-env/bin/python tools/pack_slab.py "$SHARD1" "$BUNDLE" --full --second-shard "$SHARD2"
build/pack-env/bin/python tools/pack_slab.py "$MTP_GGUF" "$BUNDLE" --mtp-only

# qwen35moe (Ornith 35B or Qwen3.5-122B)
build/pack-env/bin/python tools/pack_slab.py "$MODEL" "$BUNDLE" --full

# qwen4exp (Swift 35B)
build/pack-env/bin/python tools/pack_slab.py "$MODEL" "$BUNDLE" --full-lookup "$LOOKUP"
```

Check the output files above. If packing fails, preserve the original GGUF and report the failing file or tensor. Never delete an existing bundle to retry.

## Verify one short prompt

```sh
./build/rdna-infer run "$BUNDLE" --ctx 4096 --chunk 512 --vram-reserve-mb 2500 \
  -p "Write a C function that returns the larger of two integers." \
  --max-tokens 64 --no-think --validate --stats
```

Check for coherent output, exit code 0 and `val_errors=0`. If running through the optional `scripts/safe_gpu_run.sh` wrapper, also record its peak temperatures and minimum free VRAM, and stop if it trips.

## Hand back a working command

Give the user the build path, test results, detected GPU and driver, bundle path and the command you verified. Distinguish a CPU-only build from a successful model run. For a local API, start with the context size that passed the short prompt. Increase it only after checking memory headroom.

```sh
./build/rdna-infer serve "$BUNDLE" --host 127.0.0.1 --port 8080 \
  --ctx 4096 --vram-reserve-mb 2500 --chunk 512
```

Leave `--validate` off for daily serving. If the user wants the server running, check `curl -fsS http://127.0.0.1:8080/health` from another terminal. Keep it on loopback by default. A non-loopback bind requires `--api-key`.
