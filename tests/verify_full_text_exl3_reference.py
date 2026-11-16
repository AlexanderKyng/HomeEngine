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
    cache = Cache(model, max_num_tokens=256, max_batch_size=1, recurrent_dtype=torch.float)
    t_load = time.perf_counter()
    # ExLlama's flash cache requires a 256-token page even though this parity prompt is three tokens.
    model.load(use_per_device=[22, 22], max_chunk_size=256, max_output_size=1,
               max_batch_size=1, progressbar=True)
    load_sec = time.perf_counter() - t_load

    pre_ids = torch.tensor([[42, 314, 159]], dtype=torch.long)
    dec_ids = torch.tensor([[265]], dtype=torch.long)
    params = {"cache": cache, "batch_shape": (1, 256), "past_len": 0, "attn_mode": "flash_attn"}
    block_idx = 0
    captured_chunks: list[list[torch.Tensor]] = [[] for _ in range(48)]
    active_tag = "prefill"
    stage_captures: dict[str, dict[str, torch.Tensor]] = {"prefill": {}, "decode": {}}
    for module in model.modules:
        if isinstance(module, Embedding):
            original_forward = module.forward

            def capture_embedding(x, params, _forward=original_forward):
                y = _forward(x, params)
                stage_captures[active_tag]["token_embeddings"] = y.detach()
                return y

            module.forward = capture_embedding
        elif isinstance(module, ExpandStreams):
            original_forward = module.forward

            def capture_expand(x, params, _forward=original_forward):
                y = _forward(x, params)
                stage_captures[active_tag]["expanded_streams"] = y.detach()
                return y

            module.forward = capture_expand
        elif isinstance(module, PLELayer):
            original_forward = module.forward

            def capture_ple(x, params, _forward=original_forward):
                ple_input = logical_stream_boundary(x, params)
                y = _forward(x, params)
                stage_captures[active_tag]["ple_input"] = ple_input.detach()
                stage_captures[active_tag]["ple_output"] = y.detach()
                return y

            module.forward = capture_ple
        elif isinstance(module, TransformerBlock):
            idx = block_idx
            block_idx += 1
            original_forward = module.forward

            def capture_block(x, params, _forward=original_forward, _idx=idx):
                block_input = logical_stream_boundary(x, params) if _idx == 0 else None
                y = _forward(x, params)
                boundary = logical_stream_boundary(y, params)
                if block_input is not None:
                    stage_captures[active_tag]["layer0_input"] = block_input
                    stage_captures[active_tag]["layer0_output"] = boundary.detach()
                if active_tag == "prefill":
                    captured_chunks[_idx].append(boundary.to(torch.bfloat16).detach().cpu().contiguous())
                elif _idx == 0:
                    stage_captures[active_tag][f"layer_{_idx:02d}"] = boundary.detach()
                return y

            module.forward = capture_block
    if block_idx != 48:
        raise RuntimeError(f"expected 48 transformer blocks, found {block_idx}")
    t0 = time.perf_counter()
    pre = model.forward(pre_ids, params)
    torch.cuda.synchronize()
    pre_sec = time.perf_counter() - t0
    for idx, chunks in enumerate(captured_chunks):
        if not chunks:
            raise RuntimeError(f"layer {idx} produced no boundary output")
        boundary = torch.cat(chunks, dim=1).contiguous()
        if boundary.shape != (1, 3, 4, 2560):
            raise RuntimeError(f"layer {idx} boundary shape mismatch: {tuple(boundary.shape)}")
        boundary.view(torch.uint16).numpy().tofile(args.out / f"layer_{idx:02d}.bf16")
    for name, tensor in stage_captures["prefill"].items():
        save_stage(args.out, "prefill", name, tensor)
    states = params["recurrent_states"]

    params_dec = {"cache": cache, "batch_shape": (1, 256), "past_len": 3,
                  "attn_mode": "flash_attn", "recurrent_states": states}
    active_tag = "decode"
    t1 = time.perf_counter()
    dec = model.forward(dec_ids, params_dec)
    torch.cuda.synchronize()
    dec_sec = time.perf_counter() - t1

    if pre is None or tuple(pre.shape) != (1, 3, cfg.vocab_size):
        raise RuntimeError(f"unexpected reference prefill output: {None if pre is None else tuple(pre.shape)}")
    if dec is None or tuple(dec.shape) != (1, 1, cfg.vocab_size):
        raise RuntimeError(f"unexpected reference decode output: {None if dec is None else tuple(dec.shape)}")
    pre.float().cpu().contiguous().numpy().tofile(args.out / "prefill_logits.f32")
    dec.float().cpu().contiguous().numpy().tofile(args.out / "decode_logits.f32")
    for name, tensor in stage_captures["decode"].items():
        save_stage(args.out, "decode", name, tensor)
    meta = {
        "checkpoint": str(args.checkpoint), "architecture": cfg.architecture,
        "layer_count": cfg.num_hidden_layers, "token_ids": [42, 314, 159, 265],
        "prefill_tokens": 3, "decode_tokens": 1, "moe_cpu_split": args.cpu_expert_split,
        "captured_layer_boundaries": block_idx,
        "boundary_capture_semantics": "deferred hc_pending and resid_pending are materialized on a clone",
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
