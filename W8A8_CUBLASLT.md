# W8A8 cuBLASLt GEMM

HomeEngine now has an SM86 W8A8 operator for signed INT8 `[M,K] × [K,N]` inputs and an INT32 `[M,N]` output. It uses `CUBLAS_COMPUTE_32I`, requires a cuBLASLt heuristic whose numerical implementation flags report IMMA, INT8 inputs, and an INT32 accumulator, and throws if no such algorithm is available. There is no BF16/FP16 conversion or floating-point GEMM fallback.

The public buffers are row-major. On Ampere, cuBLASLt's documented INT8 Tensor Core path uses IMMA-specific layouts, so the operator reorders A to COL32, transposes and reorders B to COL32_2R_4R4, performs the IMMA GEMM, then reorders the INT32 result back to row-major. The transforms only move INT8 or INT32 values; their scalar coefficients are identity/zero. Their costs are included in the benchmark below. See NVIDIA's [cuBLASLt GEMM and IMMA requirements](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul).

`W8A8Gemm` receives leases for workspace and three transform buffers from `DeviceBufferPool`. It orders all input and scratch uses with `wait_for_uses_on(stream)` and records each successful or possibly-enqueued operation with `record_use(stream)` before returning or propagating a later error. The backend caches cuBLASLt layouts and heuristics by `(M,N,K)`. It accepts `N % 4 == 0` and `K % 32 == 0`, requires signed INT32 accumulation to fit for every possible INT8 input, and checks all lease capacities and device ownership.

## Build, correctness, and benchmark

Use CUDA Toolkit 13.4.x and build for the target SM86 GPUs:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/w8a8_gemm_bench --all-gpus
```

CTest retains the existing probe and buffer-pool tests and adds `w8a8_gemm_cpu_int32_reference`. The new test runs M=1, 128, and 2048 with K=5120 and N=5120 or 17408 across both GPUs, then compares every INT32 output against a CPU INT32 oracle. The test uses sparse activation rows to keep the CPU oracle bounded while still checking the full output matrix; the benchmark uses dense deterministic INT8 inputs.

The benchmark runs each GPU in turn. It uses 10 warmups and 50/30/15 measured calls for M=1/128/2048 respectively. A CUDA Event pair surrounds each complete public operator call, including both input reorder operations, the cuBLASLt IMMA GEMM, the output reorder, and pool stream-use tracking. Host input uploads and algorithm-plan creation are outside the timed interval. Throughput is computed as `2*M*N*K / median_latency`, in integer operations per second (TOPS). Each GPU's samples are independent; the GPUs are not measured concurrently.

## RTX 3090 results

Measured on two NVIDIA GeForce RTX 3090 GPUs (SM86), CUDA Toolkit 13.4.92, Release build, `CMAKE_CUDA_ARCHITECTURES=86`. Latency is the median of the event samples; TOPS counts two integer operations per multiply-accumulate.

| M | N | K | GPU 0 median (µs) | GPU 0 TOPS | GPU 1 median (µs) | GPU 1 TOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5120 | 5120 | 169.664 | 0.3090 | 169.632 | 0.3091 |
| 1 | 17408 | 5120 | 477.248 | 0.3735 | 477.184 | 0.3736 |
| 128 | 5120 | 5120 | 180.224 | 37.2364 | 180.224 | 37.2364 |
| 128 | 17408 | 5120 | 512.864 | 44.4894 | 512.960 | 44.4811 |
| 2048 | 5120 | 5120 | 722.880 | 148.5367 | 721.888 | 148.7408 |
| 2048 | 17408 | 5120 | 2341.568 | 155.9093 | 2437.120 | 149.7966 |

These are standalone operator measurements with layout-conversion costs included. They establish correctness, selected IMMA algorithm support, and isolated GEMM throughput on both cards; they do not establish end-to-end model serving performance.
