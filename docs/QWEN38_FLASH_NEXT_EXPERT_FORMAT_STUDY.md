# Qwen3.8-Flash-Next Expert Format Study

Date: 2026-11-15

Scope: one real MoE expert, layer 0 expert 0, on each RTX 3090 separately. This does not measure routing, top-10 expert aggregation, the complete MoE layer, attention, or model serving.

## Decision

Implement and integrate the existing **W4A16 Marlin** route first. It is the only tested route that preserves the checkpoint's real INT4 group-128 representation, and it is currently the fastest single-expert forward at every measured batch size. Keep W4A8 as a later optimization experiment: the tested reconstruction route was slower and used nearly twice the expert weight memory. W3A8 saved source bytes, but the executable route expanded it back to INT8 and had substantially worse numerical agreement without a runtime or memory advantage.

This recommendation is scoped to this expert and the measured implementations. The W4A8 experiment uses PyTorch `torch._int_mm` (CUTLASS IMMA), not HomeEngine's cuBLASLt W8A8 pipeline. A future integrated/fused route could change the timing.

## Checkpoint and execution representations

The checkpoint was read directly with `safetensors.safe_open`; only the three projections for one expert were loaded. The original files were not written or modified. The tensors are symmetric signed INT4, group size 128, packed eight values per `int32`, with BF16 group scales and an explicit `[N,K]` shape tensor. The observed projection shapes are gate/up `[640,2560]` and down `[2560,640]`.

| Route | Execution representation | Bytes per expert | Notes |
|---|---|---:|---|
| W4A16 | W4 group-128 packed weights + scales; vLLM Marlin layout | 2,534,400 B (2.42 MiB) | Marlin preprocessing measured separately; no dense expansion |
| W4A8 | Reconstruct W4 to per-output signed INT8 weights; dynamic per-token INT8 activations; IMMA | 4,930,560 B (4.70 MiB) | This is a W8A8 execution footprint derived from the W4 source; scales are per output |
| W3A8 | Temporary signed W3 group-128 packing, then expand/requantize to the same per-output INT8 IMMA route | 2,042,880 B (1.95 MiB) packed source; 4,930,560 B executable | Actual packed source is 19.4% smaller than W4 here due to `int32` packing/padding. Runtime weights occupy the same bytes as W4A8 after expansion. |

The activation quantization is dynamic and row-wise. W4A8/W3A8 results use INT32 accumulation and BF16 output. For batch 1, local `torch._int_mm` requires M at least 32, so the experiment pads the activation matrix to M=32. Its batch-1 result therefore includes this shape workaround.

## CUDA latency

CUDA Graph replay, median of repeated samples, single GPU process per card. RTX 3090, SM86; PyTorch 2.14.0+cu130, CUDA runtime 13.0. Timings are microseconds for the complete single-expert forward: gate, up, SwiGLU and down. GPU0 and GPU1 were benchmarked in separate processes, not concurrently.

| Logical M | W4A16 Marlin GPU0 / GPU1 | W4A8 INT8 IMMA GPU0 / GPU1 | W3A8 expanded INT8 IMMA GPU0 / GPU1 |
|---:|---:|---:|---:|
| 1 | 32.6 / 32.8 | 136.8 / 136.2 | 119.6 / 131.6 |
| 128 | 46.6 / 46.5 | 134.9 / 133.3 | 134.1 / 133.9 |
| 512 | 71.8 / 73.6 | 352.4 / 351.6 | 351.7 / 355.1 |
| 2048 | 267.6 / 262.2 | 1343.4 / 1341.5 | 1344.8 / 1343.4 |

At M=1, 128, 512, and 2048, W4A8 relative L2 error against W4A16 was respectively 2.89%, 2.58%, 2.62%, and 2.61%. W3A8 was 38.9%, 43.5%, 43.7%, and 43.5%. These temporary reconstructions were not quality-optimized; they establish execution feasibility and parity cost only. W4A16 was the reference route, so its self-difference is zero by construction.

These are isolated expert timings, not MoE token throughput: they omit router/top-k, expert dispatch/combination, inter-GPU traffic, and serving scheduling. No whole-MoE speedup is inferred.

## Preparation and memory

Measured preprocessing was separated from steady-state CUDA Graph latency. Reading the selected Safetensors tensors took 7.7–10.8 ms in the two initial runs. W4-to-Marlin repack took 18.7–19.1 ms, followed by about 0.85–0.91 ms H2D for the source. W4-to-INT8 reconstruction took 7.7–9.3 ms in those runs and about 0.88 ms H2D. W3 pack plus expand/requantize took 22.1–31.2 ms and about 0.69–0.72 ms H2D. A later CPU-pinned rerun had much larger first-call conversion times (0.50 s W4 decode, 84 ms W4A8 reconstruction, 0.72 s W3 conversion), so conversion timing is sensitive to CPU first-use/thread state and is not treated as a stable throughput result.

All three representations co-resident in the benchmark process used about 23.6 MiB of PyTorch allocated VRAM, including temporary tensors and scratch. That is not a model occupancy measurement. The exact representation footprints above are more useful per expert. With 512 experts and 48 layers, the observed expert footprint extrapolates to roughly 58 GiB W4 or 115 GiB W8 execution weights, before non-expert tensors and runtime memory. Both RTX 3090s have 24 GiB; expert placement/streaming or model parallelism is still required.

The Ryzen 9 7900 exposes AVX-512 VNNI, AVX-512 BF16, 12 cores/24 threads and one NUMA node. The CPU candidate used oneDNN-backed `torch._int_mm` on these real reconstructed weights, including activation quantization and all three expert projections plus SwiGLU. Under the measured run pinned to CPUs 0–11:

| CPU threads | M=1 W4A8 / W3A8 (µs) | M=128 W4A8 / W3A8 (µs) |
|---:|---:|---:|
| 1 | 225.9 / 223.9 | 2685.6 / 2633.5 |
| 4 | 145.6 / 143.0 | 1169.4 / 957.8 |
| 8 | 172.9 / 166.5 | 897.7 / 890.0 |
| 12 | anomalous 8229.6 / 278.2 | 875.1 / 910.4 |

The M=1, 12-thread W4A8 value is an outlier and should not be used as a stable estimate. These are single-expert CPU timings; they do not establish a beneficial CPU-offload policy. VNNI consumes INT8 after unpack/reconstruction; it does not execute packed W3 or W4 directly. W3 offers no CPU runtime footprint reduction in this tested path. Current host snapshot: 91 GiB RAM, 67 GiB available and 6.1 GiB swap already used. Keeping all experts in W4 is around the available-memory limit before model/runtime tensors; expanding the experts to W8 exceeds total RAM. Full CPU residency/offload is therefore not supported by this memory budget without streaming or a different placement plan.

## Profiling and reproduction

The benchmark harness is [qwen38_flash_next_expert_formats.py](../benchmarks/qwen38_flash_next_expert_formats.py). It accepts a local checkpoint path and never writes to it. Reproduce one card at a time:

```bash
python benchmarks/qwen38_flash_next_expert_formats.py \
  --checkpoint-dir /path/to/local/Qwen3.8-Flash-Next-checkpoint \
  --gpus 0  --batch-sizes 1 128 512 2048 \
  --warmup 20 --samples 9 --repetitions 20
```

Repeat with `--gpus 1`. To measure CPU candidate forwards, add `--cpu-batch-sizes 1 128 --cpu-threads 1 4 8 12`.

Nsight Systems on GPU0/M=128 identified CUTLASS IMMA as the largest individual W8A8 kernel, averaging about 18.1 µs over 24 launches; Marlin averaged about 15.2 µs over 12 launches. This is kernel profiling, not a complete hardware-counter or utilization study. Nsight Compute could not access GPU counters (`ERR_NVGPUCTRPERM`), so occupancy, Tensor Core utilization and roofline counters are unverified. The experiment does not establish an end-to-end MoE throughput result.
