# W8A8 BF16 Linear Pipeline

The complete SM86 projection API is `homeengine::cuda::w8a8_linear_prepared()`:

```cpp
homeengine::cuda::W8A8Gemm gemm(workspace_lease);
gemm.prepare_weights(row_major_int8_weights, prepared_int8_weights,
                     n, k, weight_stream);  // once per weight tensor

homeengine::cuda::w8a8_linear_prepared(
    gemm, input_bf16, activation_int8, activation_scales,
    prepared_int8_weights, weight_scales, accumulators_int32,
    output_bf16, m, n, k, compute_stream);
```

The call enqueues row-wise BF16-to-INT8 quantization, prepared cuBLASLt INT8
IMMA GEMM with exact INT32 accumulation, and FP32-scaled BF16-RNE output
conversion. Weight scales are FP32 `[N]`; activation scales are FP32 `[M]`.
Weight preparation remains an explicit one-time operation. The pipeline takes
already prepared INT8 weights and does not copy, transform, or quantize them
again. Every temporary and persistent device allocation is a `BufferLease`
from the existing per-device pools. Components enqueue cross-stream waits and
record use on the provided stream; the pipeline itself performs no host or
device-wide synchronization.

## Build and validation

```bash
cmake -S . -B .agents/progress/w8a8-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build .agents/progress/w8a8-build -j 4
ctest --test-dir .agents/progress/w8a8-build --output-on-failure
./.agents/progress/w8a8-build/w8a8_linear_bench
```

The pipeline CTest uses `K=5120`, `N=5120`, and `M=1,128,2048`, plus the
Qwen MLP width `N=17408` at `M=1`. It runs on both RTX 3090s. The inputs and
weights are synthetic; activation rows are sparse (eight nonzero BF16 values)
to keep the independent CPU oracle bounded. Synthetic BF16 inputs and weights
are quantized with independent CPU code. The test checks every
INT32 accumulator and every output BF16 bit against an independent CPU W8A8
reference. It separately calculates the output error against a CPU FP32 dot
product of the original BF16 activations and weights.

| GPU | M | N | K | Relative L2 vs BF16/FP32 | Max absolute error |
|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 5120 | 5120 | 0.005144 | 0.063992 |
| 0 | 128 | 5120 | 5120 | 0.005511 | 0.091442 |
| 0 | 2048 | 5120 | 5120 | 0.005411 | 0.096252 |
| 0 | 1 | 17408 | 5120 | 0.005295 | 0.071469 |
| 1 | 1 | 5120 | 5120 | 0.005119 | 0.081448 |
| 1 | 128 | 5120 | 5120 | 0.005398 | 0.084463 |
| 1 | 2048 | 5120 | 5120 | 0.005420 | 0.098984 |
| 1 | 1 | 17408 | 5120 | 0.005211 | 0.046685 |

Exact CPU INT32 and BF16 W8A8 checks passed for all eight cases. The error
metrics above quantify activation and weight quantization relative to the
unquantized BF16 input/weight projection; they are not a model-quality claim.

## CUDA Event benchmark

The benchmark prepares each INT8 weight matrix once before warmup and reuses
it for all runs. For each shape it reports the median of nine samples, each
averaged over ten invocations. Timed stages include the pool's stream-ordering
events. CUDA Events measure activation quantization, INT32 GEMM, the BF16
epilogue, and the full pipeline separately. The final column is effective
integer GEMM throughput `2*M*N*K / full_pipeline_latency`; it includes
quantization and epilogue time. The two GPUs were benchmarked serially while
otherwise idle.

| GPU | M | N | K | Quantize (µs) | INT8→INT32 GEMM (µs) | INT32→BF16 (µs) | Full pipeline (µs) | Pipeline p10–p90 (µs) | Effective TOPS |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1 | 5120 | 5120 | 4.080 | 34.816 | 2.560 | 41.882 | 41.562–43.008 | 1.252 |
| 0 | 128 | 5120 | 5120 | 4.922 | 42.381 | 5.085 | 54.771 | 54.374–55.091 | 122.526 |
| 0 | 2048 | 5120 | 5120 | 45.261 | 437.965 | 81.005 | 565.539 | 564.634–565.965 | 189.862 |
| 0 | 1 | 17408 | 5120 | 3.994 | 107.008 | 2.560 | 114.061 | 113.766–114.688 | 1.563 |
| 0 | 128 | 17408 | 5120 | 4.291 | 124.518 | 17.920 | 146.330 | 146.022–147.354 | 155.929 |
| 0 | 2048 | 17408 | 5120 | 45.254 | 1465.958 | 256.410 | 1725.645 | 1700.045–1726.874 | 211.557 |
| 1 | 1 | 5120 | 5120 | 4.013 | 34.816 | 2.662 | 41.677 | 41.466–42.803 | 1.258 |
| 1 | 128 | 5120 | 5120 | 4.989 | 42.394 | 4.918 | 54.813 | 54.374–55.277 | 122.433 |
| 1 | 2048 | 5120 | 5120 | 45.328 | 439.091 | 81.072 | 565.555 | 563.898–566.784 | 189.856 |
| 1 | 1 | 17408 | 5120 | 4.064 | 107.091 | 2.560 | 113.936 | 113.734–114.688 | 1.565 |
| 1 | 128 | 17408 | 5120 | 4.915 | 126.362 | 18.432 | 146.432 | 145.811–148.173 | 155.820 |
| 1 | 2048 | 17408 | 5120 | 45.261 | 1446.720 | 256.205 | 1724.006 | 1694.592–1725.440 | 211.758 |

The performance benchmark also uses synthetic constant BF16 activations and
INT8 weights. These are local projection-kernel measurements, not a realistic
Qwen activation/weight quality assessment or end-to-end model serving result.
CUDA 13.4.92, Release build, `CMAKE_CUDA_ARCHITECTURES=86`, dual NVIDIA GeForce
RTX 3090 (SM86).
