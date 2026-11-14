# W8A8 cuBLASLt GEMM

HomeEngine now has an SM86 W8A8 operator for signed INT8 `[M,K] × [K,N]` inputs and an INT32 `[M,N]` output. It uses `CUBLAS_COMPUTE_32I`, requires a cuBLASLt heuristic whose numerical implementation flags report IMMA, INT8 inputs, and an INT32 accumulator, and throws if no such algorithm is available. There is no BF16/FP16 conversion or floating-point GEMM fallback.

The public buffers are row-major (`A[M,K]`, `B[K,N]`, `C[M,N]`). On Ampere (SM86), instead of the 4-kernel `COL32` / `COL32_2R_4R4` pipeline (which required transforming `A`, `B`, and `C` and introduced silent FP32 rounding on `|INT32| > 2^24` via `CUDA_R_32F` transform descriptors), the backend uses a regular column-major `TN` mapping (`C_col[N, M] = (B_T_col[K, N])^T * A_col[K, M]`). This reads row-major `A` and writes row-major `C` directly with zero transforms on `A` and `C` (preserving bit-exact INT32 accumulation), transposes `B` via a shared-memory bank-conflict-free CUDA kernel (`transpose_b_kn_to_nk_kernel`), and selects SM86-tuned IMMA kernels (`algoId=21` when `N % 16 == 0`, or heuristic/fallback `{21, 23}` with 4-byte alignment when `N % 4 == 0`). See NVIDIA's [cuBLASLt GEMM and IMMA requirements](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul).

`W8A8Gemm` retains the same constructor signature accepting `DeviceBufferPool` leases (`workspace`, `tensor_a`, `tensor_b`, `tensor_c`), using `tensor_b` for the transposed weight matrix and ordering accesses via `wait_for_uses_on(stream)` and `record_use(stream)` before returning or propagating errors. The backend caches cuBLASLt layouts and algorithms by `(M,N,K)`. It accepts `N % 4 == 0` and `K % 32 == 0`, requires signed INT32 accumulation to fit for every possible INT8 input, and checks all lease capacities and device ownership.

## Build, correctness, and benchmark

Use CUDA Toolkit 13.4.x and build for the target SM86 GPUs:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/w8a8_gemm_bench --all-gpus
```

CTest retains the existing probe and buffer-pool tests and adds `w8a8_gemm_cpu_int32_reference`. The test runs M=1, 128, and 2048 with K=5120 and N=5120 or 17408 across both GPUs using sparse activation rows, plus a dense high-magnitude case (`M=4, N=5124, K=5120`, `N % 16 != 0`) across both GPUs to verify 4-byte-aligned IMMA fallback and bit-exact INT32 parity for odd accumulators with `|INT32| > 2^24`. Every output element is compared against a CPU INT32 oracle; the benchmark uses dense deterministic INT8 inputs.

The benchmark runs each GPU in turn. It uses 10 warmups and 50/30/15 measured calls for M=1/128/2048 respectively. A CUDA Event pair surrounds each complete public operator call, including the `B` transpose kernel, the cuBLASLt IMMA GEMM, and pool stream-use tracking. Host input uploads and algorithm-plan creation are outside the timed interval. Throughput is computed as `2*M*N*K / median_latency`, in integer operations per second (TOPS). Each GPU's samples are independent; the GPUs are not measured concurrently.

## RTX 3090 results

Measured on two NVIDIA GeForce RTX 3090 GPUs (SM86), CUDA Toolkit 13.4.92, Release build, `CMAKE_CUDA_ARCHITECTURES=86`. Latency is the median of the event samples; TOPS counts two integer operations per multiply-accumulate.

| M | N | K | GPU 0 median (µs) | GPU 0 TOPS | GPU 1 median (µs) | GPU 1 TOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5120 | 5120 | 104.448 | 0.5020 | 104.448 | 0.5020 |
| 1 | 17408 | 5120 | 345.312 | 0.5162 | 346.112 | 0.5150 |
| 128 | 5120 | 5120 | 111.424 | 60.2284 | 110.592 | 60.6815 |
| 128 | 17408 | 5120 | 363.520 | 62.7669 | 363.520 | 62.7669 |
| 2048 | 5120 | 5120 | 508.928 | 210.9811 | 509.760 | 210.6367 |
| 2048 | 17408 | 5120 | 1682.176 | 217.0238 | 1682.432 | 216.9908 |

These are standalone operator measurements with weight-transpose costs included. Compared to the initial `COL32` / `COL32_2R_4R4` baseline (`a87c087`), median latency drops by 27.5%–38.6% across all cases (+37.8% to +63.0% TOPS). They establish correctness, selected IMMA algorithm support, and isolated GEMM throughput on both cards; they do not establish end-to-end model serving performance.
