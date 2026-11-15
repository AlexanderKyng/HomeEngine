#!/usr/bin/env python3
"""Single real-expert format study; never loads or modifies the full checkpoint."""

from __future__ import annotations

import argparse
import json
import statistics
import socket
import time
from fractions import Fraction
from pathlib import Path

import torch
import torch.nn.functional as F
from compressed_tensors.compressors.pack_quantized.helpers import (
    pack_to_int32,
    unpack_from_int32,
)
from safetensors import safe_open
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.marlin import (
    MarlinLinearKernel,
)
from vllm.model_executor.parameter import GroupQuantScaleParameter, PackedvLLMParameter
from vllm.scalar_type import scalar_types
from vllm.distributed import init_distributed_environment, initialize_model_parallel
from vllm.config import VllmConfig
from vllm.config.vllm import set_current_vllm_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 128, 512])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--cpu-threads", type=int, nargs="+", default=[1, 4, 8, 12])
    parser.add_argument("--cpu-batch-sizes", type=int, nargs="+", default=[1, 128])
    return parser.parse_args()


def load_expert(checkpoint_dir: Path, device: torch.device):
    shard = checkpoint_dir / "model-00001-of-00017.safetensors"
    prefix = "model.language_model.layers.0.mlp.experts.0."
    tensors = {}
    read_start = time.perf_counter()
    with safe_open(shard, framework="pt", device="cpu") as f:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight_packed", "weight_scale", "weight_shape"):
                name = f"{prefix}{proj}.{suffix}"
                tensors[(proj, suffix)] = f.get_tensor(name).contiguous()
    read_ms = (time.perf_counter() - read_start) * 1000.0

    projections = {}
    decode_start = time.perf_counter()
    for proj in ("gate_proj", "up_proj", "down_proj"):
        shape = tuple(int(x) for x in tensors[(proj, "weight_shape")].tolist())
        packed = tensors[(proj, "weight_packed")]
        scales = tensors[(proj, "weight_scale")]
        n, k = shape
        if packed.dtype != torch.int32 or tuple(packed.shape) != (n, k // 8):
            raise RuntimeError(f"unexpected packed layout for {proj}: {packed.dtype} {tuple(packed.shape)} / {shape}")
        if scales.dtype != torch.bfloat16 or tuple(scales.shape) != (n, k // 128):
            raise RuntimeError(f"unexpected scales for {proj}: {scales.dtype} {tuple(scales.shape)}")
        q4 = unpack_from_int32(packed, 4, torch.Size(shape)).to(torch.int8).contiguous()
        dequant = q4.float() * scales.float().repeat_interleave(128, dim=1)
        projections[proj] = {
            "shape": shape,
            "packed_cpu": packed,
            "scales_cpu": scales,
            "q4_cpu": q4,
            "dequant_cpu": dequant.contiguous(),
            "packed_cpu_only": packed,
        }
    decode_ms = (time.perf_counter() - decode_start) * 1000.0
    upload_start = time.perf_counter()
    for p in projections.values():
        p["packed"] = p["packed_cpu"].to(device)
        p["scales"] = p["scales_cpu"].to(device)
    torch.cuda.synchronize(device)
    upload_ms = (time.perf_counter() - upload_start) * 1000.0
    return projections, read_ms, decode_ms, upload_ms


class MarlinProjection:
    def __init__(self, packed: torch.Tensor, scales: torch.Tensor, n: int, k: int):
        class Layer(torch.nn.Module):
            pass

        layer = Layer()
        layer.weight = PackedvLLMParameter(
            data=packed.clone(), input_dim=1, output_dim=0, packed_dim=1,
            packed_factor=Fraction(8, 1), weight_loader=lambda *_: None,
        )
        layer.weight_scale = GroupQuantScaleParameter(
            data=scales.clone(), input_dim=1, output_dim=0,
            weight_loader=lambda *_: None,
        )
        layer.bias = None
        layer.input_global_scale = None
        config = MPLinearLayerConfig(
            full_weight_shape=(k, n), partition_weight_shape=(k, n),
            weight_type=scalar_types.uint4b8, act_type=torch.bfloat16,
            group_size=128, zero_points=False,
        )
        kernel = MarlinLinearKernel(config, "weight", "weight_scale")
        kernel.process_weights_after_loading(layer)
        self.layer, self.kernel = layer, kernel

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.kernel.apply_weights(self.layer, x)


def cuda_quantize_activation(x: torch.Tensor):
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-12) / 127.0
    return torch.round(xf / scale).clamp(-127, 127).to(torch.int8), scale


def make_w8_candidate(dequant_cpu: torch.Tensor):
    row_scale = dequant_cpu.abs().amax(dim=1).clamp_min(1.0e-12) / 127.0
    q8 = torch.round(dequant_cpu / row_scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q8.contiguous(), row_scale.contiguous()


def make_w3_candidate(dequant_cpu: torch.Tensor):
    n, k = dequant_cpu.shape
    grouped = dequant_cpu.reshape(n, k // 128, 128)
    group_scale = grouped.abs().amax(dim=-1).clamp_min(1.0e-12) / 7.0
    q3 = torch.round(grouped / group_scale[:, :, None]).clamp(-4, 3).to(torch.int8)
    q3 = q3.reshape(n, k).contiguous()
    packed3 = pack_to_int32(q3, 3).contiguous()
    decoded3 = unpack_from_int32(packed3, 3, torch.Size((n, k))).to(torch.int8)
    expanded3 = decoded3.reshape(n, k // 128, 128).float() * group_scale[:, :, None]
    row_scale = expanded3.reshape(n, k).abs().amax(dim=1).clamp_min(1.0e-12) / 127.0
    q8 = torch.round(expanded3.reshape(n, k) / row_scale[:, None]).clamp(-127, 127).to(torch.int8)
    return packed3, group_scale.to(torch.bfloat16), q8.contiguous(), row_scale.contiguous()


def make_w8_projection(q8: torch.Tensor, scale: torch.Tensor):
    wt = q8.t().contiguous()

    def linear(x: torch.Tensor) -> torch.Tensor:
        logical_m = x.shape[0]
        if logical_m < 32:
            x = F.pad(x, (0, 0, 0, 32 - logical_m))
        a8, a_scale = cuda_quantize_activation(x)
        acc = torch._int_mm(a8.contiguous(), wt)
        return (acc.float() * a_scale * scale[None, :]).to(torch.bfloat16)[:logical_m]

    return linear


def make_expert_forward(linears: dict[str, object]):
    def forward(x: torch.Tensor) -> torch.Tensor:
        gate = linears["gate_proj"](x)
        up = linears["up_proj"](x)
        middle = (F.silu(gate.float()).to(torch.bfloat16) * up).to(torch.bfloat16)
        return linears["down_proj"](middle)

    return forward


def make_dense_bf16_projection(weight: torch.Tensor):
    def linear(x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, weight)

    return linear


def make_cpu_w8_projection(q8: torch.Tensor, scale: torch.Tensor):
    wt = q8.t().contiguous()

    def linear(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        a_scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-12) / 127.0
        a8 = torch.round(xf / a_scale).clamp(-127, 127).to(torch.int8).contiguous()
        acc = torch._int_mm(a8, wt)
        return (acc.float() * a_scale * scale[None, :]).to(torch.bfloat16)

    return linear


def cuda_graph_latency(fn, x, warmup: int, samples: int, repetitions: int):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repetitions):
            fn(x)
    graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repetitions):
            graph.replay()
        stop.record()
        stop.synchronize()
        values.append(start.elapsed_time(stop) * 1000.0 / (repetitions * repetitions))
    return statistics.median(values), min(values), max(values)


def time_host(fn, repetitions: int = 3):
    values = []
    for _ in range(repetitions):
        start = time.perf_counter()
        fn()
        values.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(values)


def main():
    args = parse_args()
    if len(args.gpus) != 1:
        raise RuntimeError("Run one GPU per process; sequential device switching made CUDA Graph capture invalid in this vLLM runtime.")
    with open(args.checkpoint_dir / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)["text_config"]
    if (cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"]) != (2560, 640, 512):
        raise RuntimeError("checkpoint config does not match Qwen3.8-Flash-Next target dimensions")
    print(f"META,torch={torch.__version__},cuda={torch.version.cuda},cpu_threads={args.threads},experts=layer0.expert0")
    torch.set_num_threads(args.threads)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        dist_port = listener.getsockname()[1]
    init_distributed_environment(
        world_size=1, rank=0, local_rank=args.gpus[0], backend="gloo",
        distributed_init_method=f"tcp://127.0.0.1:{dist_port}",
    )
    with set_current_vllm_config(VllmConfig()):
        initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1, backend="gloo")
    for device_id in args.gpus:
        device = torch.device(f"cuda:{device_id}")
        torch.cuda.set_device(device)
        torch.cuda.init()
        before_free, before_total = torch.cuda.mem_get_info(device)
        projections, shard_read_ms, source_decode_ms, source_upload_ms = load_expert(args.checkpoint_dir, device)

        # W4A16 existing vLLM Marlin path; layout preprocessing is charged separately.
        t0 = time.perf_counter()
        w4a16 = {}
        for name, p in projections.items():
            n, k = p["shape"]
            w4a16[name] = MarlinProjection(p["packed"], p["scales"], n, k)
        torch.cuda.synchronize(device)
        marlin_prep_ms = (time.perf_counter() - t0) * 1000.0

        # Reconstruct INT8 candidates from this real expert; the checkpoint stays unchanged.
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        w4a8_cpu = {name: make_w8_candidate(p["dequant_cpu"]) for name, p in projections.items()}
        w4a8_cpu_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        w4a8 = {name: (q.to(device), s.to(device)) for name, (q, s) in w4a8_cpu.items()}
        torch.cuda.synchronize(device)
        w4a8_upload_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        w3a8_cpu = {name: make_w3_candidate(p["dequant_cpu"]) for name, p in projections.items()}
        w3a8_cpu_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        w3a8 = {name: (p3, gs, q8.to(device), s8.to(device)) for name, (p3, gs, q8, s8) in w3a8_cpu.items()}
        torch.cuda.synchronize(device)
        w3a8_upload_ms = (time.perf_counter() - t0) * 1000.0

        w4_fn = make_expert_forward({k: v for k, v in w4a16.items()})
        w8_fn = make_expert_forward({name: make_w8_projection(*w4a8[name]) for name in w4a8})
        w3_fn = make_expert_forward({name: make_w8_projection(w3a8[name][2], w3a8[name][3]) for name in w3a8})
        dense_fn = make_expert_forward({
            name: make_dense_bf16_projection(p["dequant_cpu"].to(device, dtype=torch.bfloat16).contiguous())
            for name, p in projections.items()
        })
        after_free, total = torch.cuda.mem_get_info(device)
        peak = torch.cuda.max_memory_allocated(device)
        print(f"GPU,{device_id},{torch.cuda.get_device_name(device)},sm=86,vram_used_before={before_total-before_free},vram_free_after_all_formats={after_free},torch_current_allocated={torch.cuda.memory_allocated(device)},torch_peak_allocated={peak}")
        print(f"PREP,{device_id},safetensors_read_cpu_ms={shard_read_ms:.3f},W4_to_dequant_cpu_ms={source_decode_ms:.3f},W4_H2D_ms={source_upload_ms:.3f},W4A16_marlin_repack_ms={marlin_prep_ms:.3f},W4A8_reconstruct_cpu_ms={w4a8_cpu_ms:.3f},W4A8_upload_ms={w4a8_upload_ms:.3f},W3A8_pack_expand_cpu_ms={w3a8_cpu_ms:.3f},W3A8_upload_ms={w3a8_upload_ms:.3f}")
        for name in ("gate_proj", "up_proj", "down_proj"):
            p = projections[name]
            source = p["packed_cpu"].numel() * 4 + p["scales_cpu"].numel() * 2
            w3 = w3a8_cpu[name][0].numel() * 4 + w3a8_cpu[name][1].numel() * 2
            w8 = w4a8[name][0].numel() + w4a8[name][1].numel() * 4
            marlin = w4a16[name].layer.weight.numel() * w4a16[name].layer.weight.element_size()
            marlin += w4a16[name].layer.weight_scale.numel() * w4a16[name].layer.weight_scale.element_size()
            print(f"WEIGHT_BYTES,{device_id},{name},W4_g128_source={source},W4A16_Marlin_exec={marlin},W3_g128_source={w3},W8A8_per_channel_exec={w8}")

        for batch in args.batch_sizes:
            print(f"MMA_SHAPE,{device_id},logical_M={batch},torch_int_mm_M={max(batch,32)}")
            x = torch.randn((batch, cfg["hidden_size"]), device=device, dtype=torch.bfloat16, generator=torch.Generator(device=device).manual_seed(1700 + batch))
            reference = dense_fn(x).float()
            torch.cuda.synchronize(device)
            for tag, fn in (("W4A16_MARLIN", w4_fn), ("W4A8_INT8_IMMA", w8_fn), ("W3A8_INT8_IMMA", w3_fn)):
                try:
                    out = fn(x)
                    torch.cuda.synchronize(device)
                    if not torch.isfinite(out.float()).all():
                        raise RuntimeError("non-finite expert output")
                    diff = out.float() - reference
                    rel_l2 = diff.norm().item() / reference.norm().clamp_min(1.0e-12).item()
                    max_abs = diff.abs().max().item()
                    marlin_out = w4_fn(x).float()
                    diff_marlin = out.float() - marlin_out
                    rel_l2_marlin = diff_marlin.norm().item() / marlin_out.norm().clamp_min(1.0e-12).item()
                    max_abs_marlin = diff_marlin.abs().max().item()
                    print(f"NUMERICS,{device_id},{batch},{tag},reference=dense_BF16_from_checkpoint_W4,max_abs={max_abs:.6g},relative_l2={rel_l2:.6g},max_abs_vs_W4A16={max_abs_marlin:.6g},relative_l2_vs_W4A16={rel_l2_marlin:.6g}")
                    p50, pmin, pmax = cuda_graph_latency(fn, x, args.warmup, args.samples, args.repetitions)
                    print(f"LATENCY_US,{device_id},{batch},{tag},p50={p50:.3f},min={pmin:.3f},max={pmax:.3f}")
                except Exception as e:
                    print(f"UNAVAILABLE,{device_id},{batch},{tag},{type(e).__name__}:{e}")
            if device_id == 0 and batch in args.cpu_batch_sizes:
                x_cpu = x.cpu()
                cpu_forwards = {
                    "W4A8_INT8_VNNI_CANDIDATE": make_expert_forward({name: make_cpu_w8_projection(*w4a8_cpu[name]) for name in w4a8_cpu}),
                    "W3A8_INT8_VNNI_CANDIDATE": make_expert_forward({name: make_cpu_w8_projection(w3a8_cpu[name][2], w3a8_cpu[name][3]) for name in w3a8_cpu}),
                }
                for threads in args.cpu_threads:
                    torch.set_num_threads(threads)
                    for tag, fn in cpu_forwards.items():
                        try:
                            for _ in range(3):
                                fn(x_cpu)
                            start = time.perf_counter()
                            repeats = 20
                            for _ in range(repeats):
                                fn(x_cpu)
                            ms = (time.perf_counter() - start) * 1000.0 / repeats
                            print(f"CPU_LATENCY_US,{threads},{batch},{tag},mean={ms*1000.0:.3f}")
                        except Exception as e:
                            print(f"CPU_UNAVAILABLE,{threads},{batch},{tag},{type(e).__name__}:{e}")
                torch.set_num_threads(args.threads)
        del projections, w4a16, w4a8, w3a8, w4a8_cpu, w3a8_cpu, w4_fn, w8_fn, w3_fn
        torch.cuda.synchronize(device)
        del device
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
