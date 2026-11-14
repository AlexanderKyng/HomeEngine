# W8A8 dense numerical fidelity

## Verdict: HOLD

The existing W8A8 pipeline produces exact INT32 accumulators and exact BF16 round-to-nearest-even outputs for all tested dense cases. Relative L2 stays below 1.40% for Gaussian and variable-amplitude data. The extreme-value and outlier stress distributions reach 11.36–17.11% relative L2 error, so the pipeline does not pass a broad-distribution fidelity gate. Keep the numeric path on HOLD until real Qwen activations and weights establish whether these stress distributions are representative or an explicit mitigation is validated.

This is a numerical verdict for synthetic dense matrices. It is not a Qwen checkpoint, model-quality, serving, or performance qualification.

## Reproduction

Build and run on the two RTX 3090s from the repository root:

```bash
cmake -S . -B .agents/progress/w8a8-build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build .agents/progress/w8a8-build --target w8a8_fidelity_test -j2
ctest --test-dir .agents/progress/w8a8-build \
  -R '^w8a8_dense_numerical_fidelity$' --output-on-failure
```

The test uses deterministic seeds and runs 72 cases: two devices × four distributions × three M values (1, 128, 2048) × three Qwen3.8 projection shapes (N,K)=(5120,5120), (17408,5120), and (5120,17408). Each matrix is generated densely in BF16. Values that would round to BF16 zero are replaced with the same-sign minimum BF16 subnormal; the harness asserts that no input or weight is zero.

Distribution recipe: Gaussian activations N(0, 0.5) and weights N(0, 0.02); extreme values inject a signed 48× multiplier with probability 0.2% per element; outliers inject a signed 32× multiplier with probability 0.1%; variable amplitude independently multiplies each activation row and weight output channel by a log-uniform factor in [10^-3, 10^2]. All generated values are rounded to BF16 before entering the references or pipeline. The density-preserving subnormal replacement only applies to rare rounded-zero samples.

## Reference and metrics

- Fidelity reference: original BF16 values are converted to FP32, then multiplied with cuBLAS SGEMM in pedantic math mode. The GEMM is FP32 and independent from the pipeline's INT8 cuBLASLt IMMA path.
- INT32 oracle: quantized INT8 operands are converted exactly to FP64; cuBLAS DGEMM computes each dot product. The absolute INT8 dot-product bound for the largest tested K=17408 is below 2^53, so these integer sums are exactly representable in FP64. The resulting accumulator is compared elementwise with the pipeline output.
- BF16 rounding: every output bit is checked against a separate host implementation of BF16 round-to-nearest-even applied to the exact INT32 accumulator and the row/column scales in the same multiplication order as the existing epilogue.
- Reported errors compare the BF16 pipeline output, converted to FP32, against the original BF16 × BF16 FP32 reference. Percentiles are elementwise absolute error and relative error; relative error uses max(|reference|, 10^-6) in the denominator. Output divergence includes BF16 bit mismatch rate against the BF16-rounded FP32 reference, sign divergence, and per-row argmax divergence.

## Results

All values below summarize minimum-to-maximum across the 18 combinations of GPU, M, and shape within each distribution. Error values are output-vs-FP32-reference. Percentile rows show the worst observed percentile across those combinations.

| Distribution | Relative L2 range | Maximum absolute error | BF16 reference bit mismatches | Sign divergence max | Top-1 divergence max (M≥128) |
|---|---:|---:|---:|---:|---:|
| Gaussian | 1.157–1.399% | 0.1050 | 84.36–87.08% | 0.527% | 6.250% |
| Extreme values | 11.36–15.89% | 9.3677 | 98.81–99.45% | 8.223% | 4.297% |
| Outliers | 11.66–17.11% | 3.2378 | 98.37–99.28% | 5.898% | 3.906% |
| Variable amplitude | 1.208–1.376% | 600.22 | 85.86–86.94% | 0.566% | 5.469% |

Worst-case absolute error percentiles across all tested shapes:

| Distribution | p50 | p90 | p99 | p99.9 |
|---|---:|---:|---:|---:|
| Gaussian | 0.01224 | 0.03041 | 0.04892 | 0.06033 |
| Extreme values | 0.7892 | 1.9817 | 3.2312 | 4.3982 |
| Outliers | 0.3379 | 0.8353 | 1.3744 | 1.7533 |
| Variable amplitude | 0.01436 | 1.7425 | 36.9928 | 141.9883 |

Worst-case relative error percentiles:

| Distribution | p50 | p90 | p99 | p99.9 |
|---|---:|---:|---:|---:|
| Gaussian | 1.374% | 8.978% | 94.33% | 2,054.6% |
| Extreme values | 25.30% | 165.6% | 1,823.3% | 23,410.2% |
| Outliers | 19.40% | 118.6% | 1,114.6% | 15,923.1% |
| Variable amplitude | 1.342% | 8.754% | 95.33% | 1,556.7% |

Large relative-error percentiles occur when the reference output is near zero; absolute percentiles and relative L2 better characterize the bulk output error. The variable-amplitude absolute maximum reflects rows/channels scaled as high as 100 and should not be compared directly to the unit-scale Gaussian absolute error. M=1 top-1 divergence is either 0% or 100% because it represents one argmax decision; for M≥128 the maximum per-case top-1 divergence was 6.25% (Gaussian), 4.30% (extreme), 3.91% (outliers), and 5.47% (variable amplitude).

Exactness over all 72 cases: **0 INT32 accumulator mismatches** and **0 BF16 RNE rounding mismatches**. BF16 reference bit mismatch rate is a fidelity divergence statistic, not a pipeline rounding failure.

Decision rule for this screening run: REJECT on any non-finite output or INT32/BF16-RNE mismatch; GO if exactness holds and all distributions stay below 2% relative L2; otherwise HOLD for further activation/weight characterization. The arithmetic gates passed, Gaussian and variable-amplitude distributions stayed below 1.40%, and the two stress distributions exceeded the 2% screen by a wide margin. This rule is a project screening threshold, not a universal W8A8 standard.

## Environment and limits

- Hardware: 2 × NVIDIA GeForce RTX 3090, tested separately as CUDA device 0 and device 1.
- Build: CUDA 13.4.92, Release, `CMAKE_CUDA_ARCHITECTURES=86`.
- Matrix shapes: M=1/128/2048; (N,K)=(5120,5120), (17408,5120), and (5120,17408). These cover hidden→hidden, hidden→intermediate, and intermediate→hidden dense linear projections for Qwen3.8-27B.
- The test does not load checkpoint weights or captured model activations. It does not validate full-model logits, generation quality, multi-GPU tensor parallel execution, or performance.
- No kernel, engine, or dependency changed. The only build-system addition registers the standalone fidelity test with CTest.
