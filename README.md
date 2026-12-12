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

## Native Looped Qwen4-35B-A3B (recurrent depth)

HomeEngine implements the published sliderforthewin/Looped-Qwen4-35B-A3B
recurrent-depth adapter (`ckpt_best_alesha_v3.safetensors`) natively in C++/CUDA —
no vLLM or Transformers dependency:

- `homeengine looped-qwen4-info --adapter PATH.safetensors [--json PATH.json] [--passes N]`
  inspects the adapter (loop geometry, tensor inventory, pass-gate folding) and runs a
  deterministic FP32 self-check of the workspace-entry / cross-pass-mixer / LoopCD math.
- `./build/looped_qwen4_bench [--adapter ... --json ...]` measures the adapter kernels
  (decode rows=1 and prefill rows=2048) on every GPU.
- `ctest --test-dir build -R looped_qwen4 --output-on-failure` runs the adapter/schedule/
  HUAM-ownership tests and the dual-GPU kernel parity + looped-executor tests.

Loop semantics: prelude `L[0,core_start)` once, core `L[core_start,core_end)` T times
(T clamped to the adapter's `max_trained_passes`; T=1 is bit-identical to the stock
model), per-pass isolated GDN/QSA state (registered as distinct HUAM logical blocks),
`HCWorkspaceEntry` at each extra-pass entry, `HCCrossPassMixer` before the QSA boundary
layers, optional LoopCD-Hidden before the coda. Backbone weights are shared by
reference across passes — never duplicated.

## License

HomeEngine is licensed under the Apache License, Version 2.0. The full text is
in `LICENSE`; the copyright line and third-party attributions are in `NOTICE`.

The EXL3 mul1 decoder and trellis-index extraction routines in
`src/exl3_kernel.cu` are adapted from ExLlamaV3 under the MIT license
(Copyright (c) 2025 Turboderp). That license text is kept verbatim in
`LICENSES/ExLlamaV3-MIT.txt` and is unaffected by the Apache-2.0 licensing of
the rest of the repository.

Most of this code was written by AI coding agents — Mistral Vibe, Codex and
Antigravity — working under human direction. The project owner set the
architecture and objectives, directed the agents, selected and rejected what
they produced, and validated the result against tests, numerical parity and
benchmarks. Sole human authorship of every line is not claimed. Model weights,
private datasets and agent working state are not distributed here.
