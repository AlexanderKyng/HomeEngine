# W8A8 cuBLASLt GEMM

HomeEngine now has an SM86 W8A8 operator for signed INT8 `[M,K] × [K,N]` inputs and an INT32 `[M,N]` output. It uses `CUBLAS_COMPUTE_32I`, requires a cuBLASLt heuristic whose numerical implementation flags report IMMA, INT8 inputs, and an INT32 accumulator, and throws if no such algorithm is available. There is no BF16/FP16 conversion or floating-point GEMM fallback.

The public buffers are row-major (`A[M,K]`, `B[K,N]`, `C[M,N]`). On Ampere (SM86), instead of the 4-kernel `COL32` / `COL32_2R_4R4` pipeline (which required transforming `A`, `B`, and `C` and introduced silent FP32 rounding on `|INT32| > 2^24` via `CUDA_R_32F` transform descriptors), the backend uses a regular column-major `TN` mapping (`C_col[N, M] = (B_T_col[K, N])^T * A_col[K, M]`). This reads row-major `A` and writes row-major `C` directly with zero transforms on `A` and `C` (preserving bit-exact INT32 accumulation), transposes `B` via a shared-memory bank-conflict-free CUDA kernel (`transpose_b_kn_to_nk_kernel`), and selects SM86-tuned IMMA kernels (`algoId=21` when `N % 16 == 0`, or heuristic/fallback `{21, 23}` with 4-byte alignment when `N % 4 == 0`). See NVIDIA's [cuBLASLt GEMM and IMMA requirements](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul).

`W8A8Gemm` supports two constructors:
- `W8A8Gemm(workspace, tensor_a, tensor_b, tensor_c)` for unprepared `matmul()` calls and in-place `prepare_weights_in_place()`.
- `explicit W8A8Gemm(workspace)` for prepared-weight execution (`prepare_weights()` + `matmul_prepared()`) without reserving permanent `tensor_a`/`tensor_b`/`tensor_c` scratch buffers.

Weights can be prepared once in `[N, K]` row-major (`column-major [K, N]`, exact size `K * N` bytes via `prepared_weight_bytes(n, k)`, zero padding overhead):
- `prepare_weights(b, prepared_b, n, k, stream)` converts `B[K,N]` into `prepared_b` asynchronously; the caller can release the staging lease `b` immediately after queueing because `BufferLease` retains CUDA event ordering until completion, keeping only one permanent `K * N` copy in VRAM.
- `prepare_weights_in_place(b, n, k, stream)` rewrites `b` in-place via the borrowed `tensor_b` scratch lease.
- `matmul_prepared(a, prepared_b, c, m, n, k, stream)` executes the IMMA GEMM directly against `prepared_b` with no weight transpose or scratch transform.

All paths validate leases, capacities, aliasing, and device ownership, order accesses via `wait_for_uses_on(stream)` / `record_use(stream)`, cache plans by `(M,N,K)`, and require `N % 4 == 0`, `K % 32 == 0`, and non-overflowing signed INT32 accumulation.

The separate `dequantize_int32_to_bf16()` epilogue converts the row-major INT32 result using FP32 activation scales `[M]` and weight scales `[N]`, then rounds once to BF16 with round-to-nearest-even. `matmul_dequantized()` and `matmul_prepared_dequantized()` enqueue GEMM and epilogue in order on the same stream. This does not change GEMM accumulation or algorithm selection. See [W8A8_INT32_BF16_EPILOGUE.md](W8A8_INT32_BF16_EPILOGUE.md) for its test and isolated cost.

## Build, correctness, and benchmark

Use CUDA Toolkit 13.4.x and build for the target SM86 GPUs:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/w8a8_gemm_bench --all-gpus
```

CTest retains the existing probe and buffer-pool tests and `w8a8_gemm_cpu_int32_reference`. The GEMM test verifies exact CPU INT32 parity across both RTX 3090s for unprepared `matmul()`, out-of-place `prepare_weights()` + cross-stream `matmul_prepared()` reuse (including immediate staging-lease release and reclamation), and `prepare_weights_in_place()` + repeated `matmul_prepared()`, covering `M=1/128/2048` (`N=5120, 17408`, `K=5120`) plus dense high-magnitude `M=4, N=5124, K=5120` (`|INT32| > 2^24`, odd values, `N % 16 != 0`).

The benchmark runs each GPU in turn and reports:
1. Pool and physical `cudaMemGetInfo` VRAM consumption (`current_4lease`, `current_minimal_tn`, and `prepared_1copy`),
2. Standalone preparation latencies (`prepare_weights` out-of-place and `prepare_weights_in_place`, 10 warmups / 50 iterations),
3. Interleaved paired comparison (`current.matmul` vs reused `prepared.matmul_prepared`) for `M=1/128/2048` and `N=5120/17408` (10 warmups, 50/30/15 measured pairs).

## RTX 3090 results

Measured on two NVIDIA GeForce RTX 3090 GPUs (SM86), CUDA Toolkit 13.4.92, Release build, `CMAKE_CUDA_ARCHITECTURES=86`.

### Weight preparation cost & VRAM (per GPU)

- Prepared weight footprint (`prepared_weight_bytes(N, K)`): `26,214,400` B (`25.00 MiB`) for `5120×5120`, `89,128,960` B (`85.00 MiB`) for `17408×5120` (**0 B permanent padding overhead**; single `K * N` copy in VRAM).
- Steady-state scratch VRAM (`max_M=2048, max_N=17408, K=5120`): **`33,554,432` B (`32.00 MiB`)** (`workspace` only via `W8A8Gemm(workspace)`) vs `122,683,392` B (`117.00 MiB`, `current_minimal_tn`) or `275,775,488` B (`263.00 MiB`, `current_4lease`).
- `prepare_weights` (out-of-place) median: `68.608 µs` (`764.18 GB/s`) on GPU 0 and `67.584 µs` (`775.76 GB/s`) on GPU 1 for `5120×5120`; `236.544 µs` (`753.59 GB/s`) on both GPUs for `17408×5120`.
- `prepare_weights_in_place` median: `132.096 µs` on both GPUs for `5120×5120`; `450.560 µs` (GPU 0) / `449.632 µs` (GPU 1) for `17408×5120`.

### Interleaved GEMM comparison (`matmul` vs reused `matmul_prepared`)

| M | N | K | GPU 0 current (µs / TOPS) | GPU 0 prepared (µs / TOPS) | GPU 0 gain | GPU 1 current (µs / TOPS) | GPU 1 prepared (µs / TOPS) | GPU 1 gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5120 | 5120 | 104.448 / 0.5020 | 36.864 / 1.4222 | **-64.7%** (2.83x) | 104.448 / 0.5020 | 36.800 / 1.4247 | **-64.8%** (2.84x) |
| 1 | 17408 | 5120 | 345.888 / 0.5154 | 109.568 / 1.6269 | **-68.3%** (3.16x) | 345.088 / 0.5166 | 109.568 / 1.6269 | **-68.2%** (3.15x) |
| 128 | 5120 | 5120 | 110.592 / 60.6815 | 44.064 / 152.2986 | **-60.2%** (2.51x) | 110.752 / 60.5938 | 44.224 / 151.7476 | **-60.1%** (2.50x) |
| 128 | 17408 | 5120 | 363.520 / 62.7669 | 125.952 / 181.1564 | **-65.4%** (2.89x) | 363.328 / 62.8000 | 125.952 / 181.1564 | **-65.3%** (2.88x) |
| 2048 | 5120 | 5120 | 508.928 / 210.9811 | 444.416 / 241.6074 | **-12.7%** (1.15x) | 508.928 / 210.9811 | 443.392 / 242.1654 | **-12.9%** (1.15x) |
| 2048 | 17408 | 5120 | 2043.648 / 178.6375 | 1807.360 / 201.9920 | **-11.6%** (1.13x) | 2129.888 / 171.4044 | 1895.424 / 192.6072 | **-11.0%** (1.12x) |

Break-even for one-time `prepare_weights()` is **1.00–1.06 calls** across all tested shapes. These remain standalone operator measurements; end-to-end model serving integration is tracked separately.
