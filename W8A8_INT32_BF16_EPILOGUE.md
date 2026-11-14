# W8A8 INT32-to-BF16 epilogue

The W8A8 backend now exposes `dequantize_int32_to_bf16()` and combined `matmul_dequantized()` / `matmul_prepared_dequantized()` calls. The epilogue reads row-major `int32[M,N]`, multiplies by FP32 activation scales `[M]` and FP32 weight scales `[N]`, and writes row-major BF16:

```text
bf16[m,n] = round_to_nearest_even_bf16(
    (float32(int32[m,n]) * activation_scale[m]) * weight_scale[n])
```

It runs as a CUDA kernel on the caller's stream. Accumulator, scales and output use existing `BufferLease` pools; the epilogue waits for prior lease uses and records all four accesses on the selected stream. The combined entry points enqueue the existing cuBLASLt GEMM followed by this kernel on that same stream. Existing GEMM algorithms and INT32 accumulation are unchanged.

## Correctness

Build for SM86 and run CTest:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`w8a8_int32_bf16_epilogue` compares every output bit to a CPU FP32 reference followed by explicit BF16 round-to-nearest-even. It runs `M=1,128,2048`, `N=5120` on both RTX 3090s. Accumulator inputs include values above `2^24`, both signs, and exact BF16 midpoint cases rounding in either direction.

## Isolated epilogue benchmark

Reproduce with `./build/w8a8_epilogue_bench`. Conditions: two NVIDIA GeForce RTX 3090s (SM86), CUDA Toolkit 13.4.92, Release, `CMAKE_CUDA_ARCHITECTURES=86`; each case uses pooled device buffers, 10 warmup launches, then 15 CUDA-event samples of 100 epilogue calls. The measured interval excludes GEMM, host transfers, allocation, and initialization. It includes the stream ordering events required by `BufferLease`.

Median microseconds (p10–p90 in parentheses):

| M | N | RTX 3090 GPU 0 | RTX 3090 GPU 1 |
|---:|---:|---:|---:|
| 1 | 5120 | 2.458 (2.418–2.509) | 2.426 (2.376–2.528) |
| 128 | 5120 | 4.618 (4.610–4.628) | 4.636 (4.628–4.647) |
| 2048 | 5120 | 80.876 (80.749–80.937) | 80.894 (80.824–80.945) |
| 1 | 17408 | 2.396 (2.384–2.447) | 2.406 (2.376–2.517) |
| 128 | 17408 | 18.248 (18.227–18.278) | 18.258 (18.248–18.268) |
| 2048 | 17408 | 253.655 (253.514–255.488) | 253.399 (253.348–254.085) |

These are standalone epilogue timings, including pool stream-ordering events, not end-to-end GEMM latency or serving measurements.
