# HomeEngine

HomeEngine is a C++20/CUDA command-line tool. The initial command probes the local NVIDIA GPUs, PCIe/NVLink topology, free device memory, and bidirectional peer-to-peer transfer availability.

## Build and run

Requires CMake 3.24 or newer, a CUDA Toolkit 13.x installation, and an NVIDIA driver. On Linux, `nvidia-smi` and PCI device sysfs entries are used to report the observed topology and negotiated PCIe link.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/homeengine probe
ctest --test-dir build --output-on-failure
```

Optional CMake flags for other hardware targets:
- `-DCMAKE_CUDA_ARCHITECTURES=<sm>` (defaults to `86`)
- `-DHOMEENGINE_CPU_MARCH=<arch>` (defaults to `native`; set to `""` for portable AVX-512 VNNI flags)

The probe exits successfully when it finds exactly two RTX 3090 GPUs, reads each negotiated PCIe link, detects an NVLink path, and verifies a peer copy in both directions. The CTest smoke test runs the same hardware probe.

## P2P transfer benchmark

Run the repeatable GPU-to-GPU benchmark with:

```sh
./build/homeengine bench-p2p
```

It measures `cudaMemcpyPeerAsync` with CUDA Events for 4 KiB, 1 MiB, and 64 MiB transfers in both directions. Each case uses 20 warmup copies and 50 measured copies; the output reports median latency in microseconds and decimal gigabytes per second (Go/s). Allocation, host-to-device setup, and integrity readback are outside the timed interval. The final destination buffer is compared byte-for-byte with the deterministic source payload. The benchmark requires exactly two CUDA devices with bidirectional peer access.

## W8A8 INT8 GEMM

Run the cuBLASLt IMMA backend benchmark with `./build/w8a8_gemm_bench --all-gpus`.

The backend also provides a pooled, stream-ordered INT32-to-BF16 dequantization epilogue with per-token activation and per-output-channel weight scales. Run `./build/w8a8_epilogue_bench` to measure it apart from GEMM.

For pooled, asynchronous SM86 activation conversion, run `./build/activation_quantization_bench`; `ctest --test-dir build -R activation_bf16_to_int8_cpu_reference --output-on-failure` checks the BF16-to-INT8 operator against a CPU reference across both CUDA devices.
