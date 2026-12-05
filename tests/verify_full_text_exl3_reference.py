#!/usr/bin/env python3
"""Emit ExLlamaV3 full-text logits for the fixed native 48-layer parity case."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

_exllamav3_root = os.environ.get("EXLLAMAV3_ROOT")
if _exllamav3_root and _exllamav3_root not in sys.path:
    sys.path.insert(0, _exllamav3_root)

from exllamav3.cache.cache import Cache  # noqa: E402
from exllamav3.model.config import Config  # noqa: E402
from exllamav3.model.model import Model  # noqa: E402
from exllamav3.modules.embedding import Embedding  # noqa: E402
from exllamav3.modules.hyperconnections import ExpandStreams  # noqa: E402
from exllamav3.modules.ple import PLELayer  # noqa: E402
from exllamav3.modules.transformer import TransformerBlock  # noqa: E402
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402


def logical_stream_boundary(x: torch.Tensor, params: dict) -> torch.Tensor:
    """Return a snapshot with ExLlama's deferred stream updates materialized.

    The production forward fuses hc_pending into the next hyper-connection mix. A boundary
    fixture must include that update, while leaving the live reference schedule untouched.
    """
    boundary = x.clone()
    pending = params.get("hc_pending")
    if pending is not None and pending[0].data_ptr() == x.data_ptr():
        _, branch, post, comb = pending
        bsz, seq, hc_count, hidden = boundary.shape
        ext.hc_apply(
            boundary.view(bsz * seq, hc_count, hidden),
            branch.reshape(bsz * seq, hidden).contiguous(),
            post.reshape(bsz * seq, hc_count).contiguous(),
            comb.reshape(bsz * seq, hc_count, hc_count).contiguous(),
            None,
            None,
        )
    pending_resid = params.get("resid_pending")
    if pending_resid is not None:
        boundary.add_(pending_resid)
    return boundary


def save_stage(out_dir: Path, tag: str, name: str, tensor: torch.Tensor) -> None:
    value = tensor.detach().to(torch.bfloat16).contiguous().cpu()
    value.view(torch.uint16).numpy().tofile(out_dir / f"{tag}_{name}.bf16")


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.environ["HOMEENGINE_EXL3_MODEL_DIR"])
        if os.environ.get("HOMEENGINE_EXL3_MODEL_DIR")
        else None,
        help="Path to the EXL3 checkpoint directory (or set HOMEENGINE_EXL3_MODEL_DIR).",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-expert-split", type=int, default=192)
    parser.add_argument("--layer0-prefix", action="store_true",
                        help="Run the complete checkpoint through Layer 0 and the following PLE stage only.")
    args = parser.parse_args()
    if args.checkpoint is None:
        parser.error("pass --checkpoint or set HOMEENGINE_EXL3_MODEL_DIR")
    if (args.checkpoint / "checkpoint" / "model.safetensors.index.json").exists():
        args.checkpoint = args.checkpoint / "checkpoint"
    args.out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.device_count() < 2:
        raise RuntimeError("the ExLlamaV3 reference run requires at least 2 CUDA devices")

    cfg = Config.from_directory(str(args.checkpoint))
    cfg.infer_params.moe_cpu_split = args.cpu_expert_split
    model = Model.from_config(cfg)
    if args.layer0_prefix:
        prefix = []
        seen_layer0 = False
        layer0_idx = None
        for module in model.modules:
            if seen_layer0 and isinstance(module, TransformerBlock):
                break
            prefix.append(module)
            if isinstance(module, TransformerBlock):
                seen_layer0 = True
                layer0_idx = len(prefix) - 1
        if not seen_layer0:
            raise RuntimeError("Layer 0 was not found in the model module list")
        model.modules = prefix
        model.last_kv_module_idx = layer0_idx
        model.prepare_layer_map()
    cache = Cache(model, max_num_tokens=256, max_batch_size=1, recurrent_dtype=torch.float)
    t_load = time.perf_counter()
    # ExLlama's flash cache requires a 256-token page even though this parity prompt is three tokens.
    model.load(use_per_device=[22, 22], max_chunk_size=256, max_output_size=1,
               max_batch_size=1, progressbar=True)
    load_sec = time.perf_counter() - t_load

    pre_ids = torch.tensor([[42, 314, 159]], dtype=torch.long)
    decode_token_ids = [265] * 5
    params = {"cache": cache, "batch_shape": (1, 256), "past_len": 0, "attn_mode": "flash_attn"}
    block_idx = 0
    captured_chunks: list[list[torch.Tensor]] = [[] for _ in range(1 if args.layer0_prefix else cfg.num_hidden_layers)]
    first_decode_chunks: list[torch.Tensor | None] = [None for _ in captured_chunks]
    decode_step = -1
    active_tag = "prefill"
    stage_captures: dict[str, dict[str, torch.Tensor]] = {"prefill": {}, "decode": {}}
    for module in model.modules:
        if isinstance(module, Embedding):
            original_forward = module.forward

            def capture_embedding(x, params, _forward=original_forward):
                y = _forward(x, params)
                stage_captures[active_tag]["token_embeddings"] = y.detach().clone()
                return y

            module.forward = capture_embedding
        elif isinstance(module, ExpandStreams):
            original_forward = module.forward

            def capture_expand(x, params, _forward=original_forward):
                y = _forward(x, params)
                stage_captures[active_tag]["expanded_streams"] = y.detach().clone()
                return y

            module.forward = capture_expand
        elif isinstance(module, PLELayer):
            original_forward = module.forward

            def capture_ple(x, params, _forward=original_forward):
                ple_input = logical_stream_boundary(x, params)
                y = _forward(x, params)
                stage_captures[active_tag]["ple_input"] = ple_input.detach()
                stage_captures[active_tag]["ple_output"] = y.detach().clone()
                return y

            module.forward = capture_ple
        elif isinstance(module, TransformerBlock):
            idx = block_idx
            block_idx += 1
            original_forward = module.forward
            if idx == 0 and module.mlp is not None:
                original_mlp_forward = module.mlp.forward
                original_routing_fn = module.mlp.routing_fn
                original_attn_mix = module.attn_hc.mix_norm
                original_attn_apply = module.attn_hc.apply_
                original_gdn_forward = module.attn.forward
                original_mlp_mix = module.mlp_hc.mix_norm

                def capture_attn_mix(streams, params, norm, _mix=original_attn_mix):
                    result = _mix(streams, params, norm)
                    stage_captures[active_tag]["layer0_attn_hc_input"] = result[2].detach().clone()
                    return result

                def capture_attn_apply(x, y, post, comb, params, _apply=original_attn_apply):
                    result = _apply(x, y, post, comb, params)
                    stage_captures[active_tag]["layer0_post_attn_streams"] = result.detach().clone()
                    return result

                def capture_gdn(x, params, *args, _forward=original_gdn_forward, **kwargs):
                    result = _forward(x, params, *args, **kwargs)
                    stage_captures[active_tag]["layer0_gdn_output"] = result.detach().clone()
                    return result

                def capture_mlp_mix(streams, params, norm, _mix=original_mlp_mix):
                    result = _mix(streams, params, norm)
                    stage_captures[active_tag]["layer0_mlp_hc_input"] = result[2].detach().clone()
                    return result

                module.attn_hc.mix_norm = capture_attn_mix
                module.attn_hc.apply_ = capture_attn_apply
                module.attn.forward = capture_gdn
                module.mlp_hc.mix_norm = capture_mlp_mix

                def capture_routing(bsz, routing_cfg, z, params, _routing=original_routing_fn):
                    selected, weights = _routing(bsz, routing_cfg, z, params)
                    stage_captures[active_tag]["layer0_routes"] = selected.detach().to("cpu").contiguous()
                    stage_captures[active_tag]["layer0_route_weights"] = weights.detach().float().to("cpu").contiguous()
                    return selected, weights

                module.mlp.routing_fn = capture_routing

                def capture_mlp(x, params, out_dtype=None, _forward=original_mlp_forward):
                    stage_captures[active_tag]["layer0_moe_input"] = x.detach().clone()
                    y = _forward(x, params, out_dtype=out_dtype)
                    stage_captures[active_tag]["layer0_moe_output"] = y.detach().clone()
                    return y

                module.mlp.forward = capture_mlp

            def capture_block(x, params, _forward=original_forward, _idx=idx):
                block_input = logical_stream_boundary(x, params) if _idx == 0 else None
                y = _forward(x, params)
                boundary = logical_stream_boundary(y, params)
                if block_input is not None:
                    stage_captures[active_tag]["layer0_input"] = block_input
                    stage_captures[active_tag]["layer0_output"] = boundary.detach()
                if active_tag == "prefill":
                    captured_chunks[_idx].append(boundary.to(torch.bfloat16).detach().cpu().contiguous())
                elif decode_step == 0:
                    first_decode_chunks[_idx] = boundary.to(torch.bfloat16).detach().cpu().contiguous()
                    if _idx == 0:
                        stage_captures[active_tag][f"layer_{_idx:02d}"] = boundary.detach()
                return y

            module.forward = capture_block
    expected_blocks = 1 if args.layer0_prefix else (40 if cfg.num_hidden_layers == 40 else 48)
    if block_idx != expected_blocks:
        raise RuntimeError(f"expected {expected_blocks} transformer blocks, found {block_idx}")
    t0 = time.perf_counter()
    pre = model.forward(pre_ids, params)
    torch.cuda.synchronize()
    pre_sec = time.perf_counter() - t0
    for idx, chunks in enumerate(captured_chunks):
        if not chunks:
            raise RuntimeError(f"layer {idx} produced no boundary output")
        boundary = torch.cat(chunks, dim=1).contiguous()
        expected_h = 2048 if cfg.num_hidden_layers == 40 else 2560
        if boundary.shape != (1, 3, 4, expected_h):
            raise RuntimeError(f"layer {idx} boundary shape mismatch: {tuple(boundary.shape)}")
        boundary.view(torch.uint16).numpy().tofile(args.out / f"layer_{idx:02d}.bf16")
    for name, tensor in stage_captures["prefill"].items():
        if name == "layer0_routes":
            tensor.to(torch.int32).numpy().tofile(args.out / "prefill_layer0_routes.i32")
        elif name == "layer0_route_weights":
            tensor.numpy().tofile(args.out / "prefill_layer0_route_weights.f32")
        else:
            save_stage(args.out, "prefill", name, tensor)
    states = params["recurrent_states"]

    params_dec = {"cache": cache, "batch_shape": (1, 256), "past_len": 3,
                  "attn_mode": "flash_attn", "recurrent_states": states}
    decode_logits = []
    decode_layer0 = []
    first_decode_captures: dict[str, torch.Tensor] = {}
    active_tag = "decode"
    t1 = time.perf_counter()
    for step, token_id in enumerate(decode_token_ids):
        decode_step = step
        dec = model.forward(torch.tensor([[token_id]], dtype=torch.long), params_dec)
        torch.cuda.synchronize()
        decode_logits.append(dec.float().cpu().contiguous())
        if "layer_00" in stage_captures["decode"]:
            decode_layer0.append(stage_captures["decode"]["layer_00"].detach().clone())
        if step == 0:
            first_decode_captures = dict(stage_captures["decode"])
        stage_captures["decode"].clear()
        params_dec["past_len"] += 1
    dec_sec = time.perf_counter() - t1

    if not args.layer0_prefix and (pre is None or tuple(pre.shape) != (1, 3, cfg.vocab_size)):  # noqa
        raise RuntimeError(f"unexpected reference prefill output: {None if pre is None else tuple(pre.shape)}")
    if not args.layer0_prefix and (dec is None or tuple(dec.shape) != (1, 1, cfg.vocab_size)):
        raise RuntimeError(f"unexpected reference decode output: {None if dec is None else tuple(dec.shape)}")
    if args.layer0_prefix:
        save_stage(args.out, "prefill", "layer0_prefix_output", pre)
        save_stage(args.out, "decode", "layer0_prefix_output", dec)
    else:
        pre.float().cpu().contiguous().numpy().tofile(args.out / "prefill_logits.f32")
        for step, logits in enumerate(decode_logits):
            logits.numpy().tofile(args.out / f"decode_logits_step_{step}.f32")
        decode_logits[0].numpy().tofile(args.out / "decode_logits.f32")
        for step, boundary in enumerate(decode_layer0):
            save_stage(args.out, f"decode_step_{step}", "layer_00", boundary)
        for idx, boundary in enumerate(first_decode_chunks):
            if boundary is None:
                raise RuntimeError(f"layer {idx} produced no first-decode boundary")
            boundary.view(torch.uint16).numpy().tofile(args.out / f"decode_step_0_layer_{idx:02d}.bf16")
    for name, tensor in first_decode_captures.items():
        if name == "layer0_routes":
            tensor.to(torch.int32).numpy().tofile(args.out / "decode_layer0_routes.i32")
        elif name == "layer0_route_weights":
            tensor.numpy().tofile(args.out / "decode_layer0_route_weights.f32")
        else:
            save_stage(args.out, "decode", name, tensor)
    meta = {
        "checkpoint": str(args.checkpoint), "architecture": cfg.architecture,
        "layer_count": cfg.num_hidden_layers, "token_ids": [42, 314, 159, *decode_token_ids],
        "prefill_tokens": 3, "decode_tokens": len(decode_token_ids),
        "decode_token_ids": decode_token_ids, "decode_state_past_lens": list(range(4, 4 + len(decode_token_ids))),
        "moe_cpu_split": args.cpu_expert_split,
        "captured_layer_boundaries": block_idx,
        "layer0_prefix_only": args.layer0_prefix,
        "boundary_capture_semantics": "deferred hc_pending and resid_pending are materialized on a clone",
        "capture_layouts": {
            "token_embeddings": [1, "tokens", 2560],
            "expanded_streams": [1, "tokens", 4, 2560],
            "layer0_input": [1, "tokens", 4, 2560],
            "layer0_output": [1, "tokens", 4, 2560],
            "ple_input": [1, "tokens", 4, 2560],
            "ple_output": [1, "tokens", 4, 2560],
            "layer0_routes": ["tokens", 10],
            "layer0_moe_input": [1, "tokens", 2560],
            "layer0_moe_output": [1, "tokens", 2560],
            "layer0_attn_hc_input": [1, "tokens", 2560],
            "layer0_gdn_output": [1, "tokens", 2560],
            "layer0_post_attn_streams": [1, "tokens", 4, 2560],
            "layer0_mlp_hc_input": [1, "tokens", 2560],
        },
        "cpu_expert_range_layer0": [512 - args.cpu_expert_split, 512]
            if args.cpu_expert_split else [],
        "load_seconds": load_sec, "prefill_seconds": pre_sec, "decode_seconds": dec_sec,
        "gpu_allocated_bytes": [torch.cuda.memory_allocated(i) for i in range(2)],
        "gpu_reserved_bytes": [torch.cuda.memory_reserved(i) for i in range(2)],
        "peak_gpu_allocated_bytes": [torch.cuda.max_memory_allocated(i) for i in range(2)],
    }
    (args.out / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    states[0].free()
    for layer in cache.layers.values():
        layer.free()
    for layer in cache.recurrent_layers.values():
        layer.free()
    cache.detach_from_model(model)
    model.unload()


if __name__ == "__main__":
    main()
