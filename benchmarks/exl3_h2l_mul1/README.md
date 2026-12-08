# H-2L-MUL1 EXL3 MoE kernel bench (SM86)

Elementary-kernel evaluation of the H-2L-MUL1 scheme from the Gemini report
(`.agents/docs/Accélération Prefill EXL3 Qwen4 SM86.md`): native EXL3 6 bpw
mul1 trellis decode in registers, INT8-limb + INT4-limb decomposition
(`q = 4*q_hi + (r+2)`), mma.m16n8k32.s8 + mma.m16n8k64.s4 with INT32
accumulation and exact affine epilogue, on one RTX 3090.

Compares three paths on real layer-5 Qwen4-35B-A3B expert weights
(EXL3 6.0 checkpoint) and real sampled activations, for m in
{8, 16, 32, 64, 128} rows per expert:

- `h2l`:  native trellis decode + s8/s4 double-limb mma (this proposal)
- `int8`: production path semantics (host pre-decoded per-column INT8 weights,
  `exl3_prepare_w8a8_prepared` scaling, row-wise [-127,127] activations)
- `fp16`: native trellis decode to FP16 + mma.m16n8k16.f16 (f32 acc)

Reference: cuBLAS SGEMM f32 on host-decoded W_hat + fwht128 + svh epilogue.

## Files

- `h2l_mul1_bench.cu`  — the whole bench (kernels, host oracle, sweep, CSVs)
- `mma_probe.cu`       — s8/s4 mma fragment-layout probes (empirical ground truth)
- `debug_tile.cu`      — GPU trellis extract vs host decode cross-check
- `scripts/build_and_run.sh` — build + full run
- `results/`           — raw logs, latency.csv, fidelity.csv, parity dumps

## Build / run

```
bash benchmarks/exl3_h2l_mul1/scripts/build_and_run.sh
```

Options: `--experts N --layer L --iters K --device D --parity-only
--skip-parity --only-m M --f16-sbmax N --f16-jsel J --f16-dump-frag`
(the last three are debug bisect switches for the fp16 path).

## Correctness status

All three paths are parity-verified against independent host oracles
(bit-exact INT32 for h2l/int8, tolerant f16-sum for fp16), at every sweep
point, over all experts. Three kernel bugs were found and fixed during
bring-up (see the Linear report): fp16 A-staging offset, missing
`__syncthreads()` after `cp.async.wait_group`, and a 16-byte out-of-bounds
trellis read in the smem staging loop.
