# SM86 BF16-to-INT8 activation quantization

`quantize_bf16_to_int8()` converts row-major BF16 activations `[M,K]` to signed INT8 `[M,K]` with one FP32 absmax scale per row `[M]`. For each row:

```text
scale = max(abs(x)) / 127
q     = clamp(round_to_nearest_even(x / scale), -127, 127)
```

An all-zero row uses scale `1.0` and produces only zero bytes. Inputs are expected to be finite. The operator supports SM86 and is asynchronous on the supplied CUDA stream. Its input, output, and scale storage must be `BufferLease`s from the same device pool. Each lease waits for prior recorded stream uses before launch and records this launch afterward, so callers can enqueue uploads and quantization on separate streams without a host synchronization. Keep leases alive until their queued users have recorded their use.

The implementation launches one 256-thread CTA per row. Threads read contiguous BF16 values, reduce local absolute maxima within warps and then across the block, publish the row scale, and make a second pass to write rounded INT8. This keeps rows independent and uses the existing buffer pool for all device storage; it adds no dependencies and does not change the GEMM or its epilogue.

## Build and correctness

With CUDA Toolkit 13.4 and an SM86 GPU:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CTest `activation_bf16_to_int8_cpu_reference` compares every INT8 output and FP32 row scale against a CPU reference for `M=1,128,2048` and `K=5120,17408` on both RTX 3090s. It covers a zero row, positive and negative RNE ties, clipping, and cross-stream upload-to-compute ordering.

## Isolated latency benchmark

Run `./build/activation_quantization_bench`. It uses pooled buffers, 20 warmup launches, 21 CUDA-event samples of 100 quantizations, and reports median plus p10/p90. The timed interval includes quantization and the existing pool stream-ordering events; it excludes host input generation, upload, allocations, and GEMM. GPU0 then GPU1 run sequentially.

Conditions: CUDA Toolkit 13.4.92, Release, `CMAKE_CUDA_ARCHITECTURES=86`, NVIDIA GeForce RTX 3090 (SM86), driver 595.99.02. Latencies in microseconds:

| M | K | GPU 0 median (p10–p90) | GPU 1 median (p10–p90) |
|---:|---:|---:|---:|
| 1 | 5120 | 4.137 (4.137–4.168) | 4.106 (4.096–4.116) |
| 128 | 5120 | 5.140 (5.138–5.171) | 5.140 (5.133–5.171) |
| 2048 | 5120 | 45.025 (44.974–45.106) | 45.028 (44.943–45.107) |
| 1 | 17408 | 8.691 (8.684–8.704) | 8.622 (8.622–8.661) |
| 128 | 17408 | 14.981 (14.950–15.002) | 14.980 (14.950–15.012) |
| 2048 | 17408 | 212.744 (212.508–212.868) | 212.992 (212.459–213.146) |

These are standalone operator timings, not a full GEMM or serving measurement.
