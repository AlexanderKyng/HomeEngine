#!/usr/bin/env python3
"""Generate real-weight golden reference fixtures for Qwen3.8-Flash-Next Layer 0
using HuggingFace `Qwen4ExpTextDecoderLayer` and `DynamicCache` across:
  1. Official BF16 checkpoint (`--official-dir` or `HOMEENGINE_OFFICIAL_MODEL_DIR`)
  2. Zankich W8A8-GDN + W4A16-MoE checkpoint (`--zankich-dir` or `HOMEENGINE_ZANKICH_MODEL_DIR`)

Outputs raw binary fixtures to `build/layer0_parity_fixtures/` for native C++/CUDA validation.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpTextDecoderLayer


DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "build" / "layer0_parity_fixtures"


def save_bf16_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.bfloat16).cpu()
    t.view(torch.uint16).numpy().tofile(path)


def save_f32_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.float32).cpu()
    t.numpy().tofile(path)


def save_i32_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.int32).cpu()
    t.numpy().tofile(path)


def load_text_config(model_dir: Path) -> Qwen4ExpTextConfig:
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    return Qwen4ExpTextConfig(**raw["text_config"])


def load_official_layer0_state(model_dir: Path) -> dict[str, torch.Tensor]:
    prefix = "model.language_model.layers.0."
    state: dict[str, torch.Tensor] = {}
    for shard in (
        "model-00001-of-00131.safetensors",
        "model-00002-of-00131.safetensors",
        "model-00003-of-00131.safetensors",
    ):
        with safe_open(model_dir / shard, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    state[k[len(prefix) :]] = sf.get_tensor(k)
    return state


def dequantize_int8_channel(weight_packed: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    # compressed_tensors symmetric INT8 packed 4 per int32 as uint8 = int8 + 128
    u8 = weight_packed.contiguous().view(torch.uint8)  # [N, K]
    i8 = u8.to(torch.int32) - 128
    w = i8.to(torch.float32) * weight_scale.to(torch.float32)
    return w.to(torch.bfloat16)


def dequantize_w4a16_g128(weight_packed: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    # compressed_tensors symmetric INT4 packed 8 per int32 as uint4 - 8
    n, k_div8 = weight_packed.shape
    shifts = torch.arange(8, device=weight_packed.device, dtype=torch.int32) * 4
    nibbles = ((weight_packed.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k_div8 * 8)
    s4 = (nibbles - 8).to(torch.float32)
    groups = (k_div8 * 8) // 128
    w = s4.reshape(n, groups, 128) * weight_scale.to(torch.float32).unsqueeze(-1)
    return w.reshape(n, k_div8 * 8).to(torch.bfloat16)


def load_zankich_layer0_dequant_state(
    model_dir: Path, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    with open(model_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    prefix = "model.language_model.layers.0."
    needed_files = sorted(set(v for k, v in weight_map.items() if k.startswith(prefix)))
    raw: dict[str, torch.Tensor] = {}
    for fn in needed_files:
        with safe_open(model_dir / fn, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    raw[k[len(prefix) :]] = sf.get_tensor(k)

    state: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if ".weight_packed" in k or ".weight_scale" in k or ".weight_shape" in k:
            continue
        state[k] = v

    w8a8_raw: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for proj in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"):
        wp = raw[f"{proj}.weight_packed"].to(device)
        ws = raw[f"{proj}.weight_scale"].to(device)
        state[f"{proj}.weight"] = dequantize_int8_channel(wp, ws).cpu()
        w8a8_raw[proj] = (wp.contiguous().view(torch.uint8).to(torch.int32) - 128, ws.squeeze(-1).float())

    num_experts = 512
    gate_up = torch.empty((num_experts, 1280, 2560), dtype=torch.bfloat16)
    down = torch.empty((num_experts, 2560, 640), dtype=torch.bfloat16)
    for e in range(num_experts):
        gp = raw[f"mlp.experts.{e}.gate_proj.weight_packed"].to(device)
        gs = raw[f"mlp.experts.{e}.gate_proj.weight_scale"].to(device)
        up = raw[f"mlp.experts.{e}.up_proj.weight_packed"].to(device)
        us = raw[f"mlp.experts.{e}.up_proj.weight_scale"].to(device)
        dp = raw[f"mlp.experts.{e}.down_proj.weight_packed"].to(device)
        ds = raw[f"mlp.experts.{e}.down_proj.weight_scale"].to(device)
        gate_up[e, :640, :] = dequantize_w4a16_g128(gp, gs).cpu()
        gate_up[e, 640:, :] = dequantize_w4a16_g128(up, us).cpu()
        down[e] = dequantize_w4a16_g128(dp, ds).cpu()
    state["mlp.experts.gate_up_proj"] = gate_up
    state["mlp.experts.down_proj"] = down
    return state, w8a8_raw


class DynamicW8A8Linear(torch.nn.Module):
    def __init__(self, weight_i8: torch.Tensor, weight_scale_f32: torch.Tensor):
        super().__init__()
        self.w_f32 = weight_i8.to(torch.float32)  # exact integer values in [-128, 127]
        self.w_scale = weight_scale_f32.to(torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2d = x.reshape(-1, x.shape[-1]).float()
        row_max = x2d.abs().amax(dim=-1, keepdim=True)
        act_scale = torch.where(row_max == 0.0, torch.ones_like(row_max), row_max / 127.0)
        q_act = torch.round(x2d / act_scale).clamp(-127, 127)
        acc = q_act @ self.w_f32.t()
        out = (acc * act_scale) * self.w_scale.unsqueeze(0)
        return out.to(x.dtype).reshape(*orig_shape, -1)


@torch.no_grad()
def select_real_tokens_triggering_expert0(
    layer: Qwen4ExpTextDecoderLayer,
    config: Qwen4ExpTextConfig,
    embed_weight: torch.Tensor,
    device: torch.device,
    target_seq_len: int = 16,
) -> tuple[list[int], int]:
    """Build a 16-token real vocabulary sequence where Layer 0 naturally routes multiple
    tokens to Expert 0 during both the prefill chunk [0..11] and decode tail [12..15]."""
    candidate_ids = list(range(100, 1600))
    emb = embed_weight[candidate_ids].to(device=device, dtype=torch.bfloat16)
    hyper = emb.unsqueeze(1).repeat(1, 1, 4)

    hit_ids: list[int] = []
    for start in range(0, len(candidate_ids), 128):
        chunk = hyper[start : start + 128]
        mixed_attn, hyper_in, inj = layer.attn_hyper_connection(chunk)
        gdn_out = layer.linear_attn(mixed_attn, cache_params=None)
        post_attn = hyper_in + (gdn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        mixed_mlp, _, _ = layer.mlp_hyper_connection(post_attn)
        _, _, top_idx = layer.mlp.gate(mixed_mlp.view(-1, 2560))
        for off, hit in enumerate((top_idx == 0).any(dim=-1).tolist()):
            if hit:
                hit_ids.append(candidate_ids[start + off])

    if not hit_ids:
        raise RuntimeError("No token in candidate range naturally routed to Expert 0")

    # Token 0 sees empty GDN history, so hit_ids[0] deterministically routes to Expert 0 in prefill.
    chosen = [hit_ids[0]] + list(range(100, 100 + target_seq_len - 1))

    # Find a real token for position 13 (inside decode tail [12..15]) that hits Expert 0
    # under the live stateful GDN context from positions 0..12.
    prefix_cache = DynamicCache(config=config)
    prefix_hyper = embed_weight[chosen[:13]].to(device=device, dtype=torch.bfloat16).unsqueeze(0).repeat(1, 1, 4)
    _ = layer(prefix_hyper, position_embeddings=(None, None), past_key_values=prefix_cache)
    conv_1 = prefix_cache.layers[0].conv_states[0]
    rec_1 = prefix_cache.layers[0].recurrent_states[0]

    for start in range(0, len(candidate_ids), 64):
        batch_ids = candidate_ids[start : start + 64]
        bsz = len(batch_ids)
        cand_cache = DynamicCache(config=config)
        cand_cache.lazy_initialization(layer_idx=0) if False else None
        _ = cand_cache.update_conv_state(conv_1.repeat(bsz, 1, 1), 0, conv_kernel_size=config.linear_conv_kernel_dim)
        # Simpler: set state on a fresh DynamicCache after dummy update
        cand_cache.layers[0].conv_states[0].copy_(conv_1.repeat(bsz, 1, 1))
        cand_cache.layers[0].recurrent_states = [rec_1.repeat(bsz, 1, 1, 1)]
        cand_cache.layers[0].is_recurrent_states_initialized = [True]
        cand_cache.layers[0].has_previous_state = [True]

        step_h = embed_weight[batch_ids].to(device=device, dtype=torch.bfloat16).unsqueeze(1).repeat(1, 1, 4)
        mixed_attn, hyper_in, inj = layer.attn_hyper_connection(step_h)
        gdn_out = layer.linear_attn(mixed_attn, cache_params=cand_cache)
        post_attn = hyper_in + (gdn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        mixed_mlp, _, _ = layer.mlp_hyper_connection(post_attn)
        _, _, top_idx = layer.mlp.gate(mixed_mlp.view(-1, 2560))
        hits = (top_idx == 0).any(dim=-1).tolist()
        if any(hits):
            chosen[13] = batch_ids[hits.index(True)]
            break

    return chosen, len(hit_ids)


@torch.no_grad()
def run_layer0_cases(
    layer: Qwen4ExpTextDecoderLayer,
    config: Qwen4ExpTextConfig,
    input_hyper: torch.Tensor,
    prefill_split: int = 12,
) -> dict[str, torch.Tensor]:
    # Case 1: Full prefill T=16
    cache_prefill = DynamicCache(config=config)
    prefill_out = layer(
        input_hyper,
        position_embeddings=(None, None),
        past_key_values=cache_prefill,
    )
    prefill_conv = cache_prefill.layers[0].conv_states[0].clone()
    prefill_rec = cache_prefill.layers[0].recurrent_states[0].clone()

    # Case 2: Chunked prefill (T=12) + 4 autoregressive single-token decode steps (T=1 each)
    cache_dec = DynamicCache(config=config)
    chunks = [
        layer(
            input_hyper[:, :prefill_split, :],
            position_embeddings=(None, None),
            past_key_values=cache_dec,
        )
    ]
    for step in range(prefill_split, input_hyper.shape[1]):
        chunks.append(
            layer(
                input_hyper[:, step : step + 1, :],
                position_embeddings=(None, None),
                past_key_values=cache_dec,
            )
        )
    decode_out = torch.cat(chunks, dim=1)
    decode_conv = cache_dec.layers[0].conv_states[0].clone()
    decode_rec = cache_dec.layers[0].recurrent_states[0].clone()

    return {
        "prefill_out": prefill_out,
        "prefill_conv": prefill_conv,
        "prefill_rec": prefill_rec,
        "decode_out": decode_out,
        "decode_conv": decode_conv,
        "decode_rec": decode_rec,
    }


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict[str, float]:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    diff = (af - bf).abs()
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "rmse": float(torch.sqrt((diff * diff).mean()).item()),
        "cosine": cos,
    }


def resolve_required_dir(cli_value: Path | None, env_var: str, flag_name: str, parser: argparse.ArgumentParser) -> Path:
    if cli_value is not None:
        return cli_value
    env_value = os.environ.get(env_var)
    if env_value:
        return Path(env_value)
    parser.error(f"{flag_name} or {env_var} is required")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--official-dir",
        type=Path,
        default=None,
        help="Path to the official BF16 checkpoint (or set HOMEENGINE_OFFICIAL_MODEL_DIR).",
    )
    parser.add_argument(
        "--zankich-dir",
        type=Path,
        default=None,
        help="Path to the Zankich quantized checkpoint (or set HOMEENGINE_ZANKICH_MODEL_DIR).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
    )
    args = parser.parse_args()
    official_dir = resolve_required_dir(
        args.official_dir, "HOMEENGINE_OFFICIAL_MODEL_DIR", "--official-dir", parser
    )
    zankich_dir = resolve_required_dir(
        args.zankich_dir, "HOMEENGINE_ZANKICH_MODEL_DIR", "--zankich-dir", parser
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    config = load_text_config(official_dir)
    config._attn_implementation = "eager"

    with safe_open(zankich_dir / "model-00015-of-00017.safetensors", framework="pt", device="cpu") as sf:
        embed_weight = sf.get_tensor("model.language_model.embed_tokens.weight")

    print("Loading Official BF16 Layer 0 into HuggingFace Qwen4ExpTextDecoderLayer...")
    official_layer = Qwen4ExpTextDecoderLayer(config, layer_idx=0).to(dtype=torch.bfloat16)
    official_state = load_official_layer0_state(official_dir)
    missing, unexpected = official_layer.load_state_dict(official_state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    official_layer = official_layer.to(device).eval()

    token_ids, num_e0_candidates = select_real_tokens_triggering_expert0(official_layer, config, embed_weight, device, 16)
    print(f"Selected 16 real tokens (found {num_e0_candidates} Expert-0 candidates in scan): {token_ids}")

    input_embeds = embed_weight[token_ids].to(device=device, dtype=torch.bfloat16)
    input_hyper = input_embeds.unsqueeze(0).repeat(1, 1, config.hc_count).contiguous()  # [1, 16, 10240]
    save_bf16_bin(args.out_dir / "input_hyper_b1_t16.bin", input_hyper)
    save_i32_bin(args.out_dir / "token_ids_16.bin", torch.tensor(token_ids, dtype=torch.int32))

    # Count actual Expert 0 hits across all 16 tokens when run through full layer router
    with torch.no_grad():
        mixed_attn, hyper_in, inj = official_layer.attn_hyper_connection(input_hyper)
        gdn_out = official_layer.linear_attn(mixed_attn, cache_params=DynamicCache(config=config))
        post_attn = hyper_in + (gdn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        mixed_mlp, _, _ = official_layer.mlp_hyper_connection(post_attn)
        _, _, top_idx = official_layer.mlp.gate(mixed_mlp.view(-1, 2560))
        bf16_e0_hits = int((top_idx == 0).sum().item())
        print(f"Official BF16 Layer 0 Expert-0 routed slots (in 16 tokens): {bf16_e0_hits}")

    bf16_res = run_layer0_cases(official_layer, config, input_hyper, prefill_split=12)
    save_bf16_bin(args.out_dir / "official_prefill_out.bin", bf16_res["prefill_out"])
    save_bf16_bin(args.out_dir / "official_prefill_conv_state.bin", bf16_res["prefill_conv"])
    save_f32_bin(args.out_dir / "official_prefill_rec_state.bin", bf16_res["prefill_rec"])
    save_bf16_bin(args.out_dir / "official_decode_out.bin", bf16_res["decode_out"])
    save_bf16_bin(args.out_dir / "official_decode_conv_state.bin", bf16_res["decode_conv"])
    save_f32_bin(args.out_dir / "official_decode_rec_state.bin", bf16_res["decode_rec"])

    print("HF BF16 prefill vs chunked+decode self-consistency:",
          metrics(bf16_res["prefill_out"], bf16_res["decode_out"]))

    del official_layer, official_state
    torch.cuda.empty_cache()

    print("Loading Zankich W8A8/W4A16 Layer 0 (dequantized) into HuggingFace Qwen4ExpTextDecoderLayer...")
    z_config = load_text_config(zankich_dir)
    z_config._attn_implementation = "eager"
    zankich_layer = Qwen4ExpTextDecoderLayer(z_config, layer_idx=0).to(dtype=torch.bfloat16)
    zankich_state, w8a8_raw = load_zankich_layer0_dequant_state(zankich_dir, device)
    missing, unexpected = zankich_layer.load_state_dict(zankich_state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    zankich_layer = zankich_layer.to(device).eval()

    with torch.no_grad():
        mixed_attn, hyper_in, inj = zankich_layer.attn_hyper_connection(input_hyper)
        gdn_out = zankich_layer.linear_attn(mixed_attn, cache_params=DynamicCache(config=z_config))
        post_attn = hyper_in + (gdn_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)
        mixed_mlp, _, _ = zankich_layer.mlp_hyper_connection(post_attn)
        _, _, top_idx = zankich_layer.mlp.gate(mixed_mlp.view(-1, 2560))
        zankich_e0_hits = int((top_idx == 0).sum().item())
        print(f"Zankich Layer 0 Expert-0 routed slots (in 16 tokens): {zankich_e0_hits}")

    z_res = run_layer0_cases(zankich_layer, z_config, input_hyper, prefill_split=12)
    save_bf16_bin(args.out_dir / "zankich_prefill_out.bin", z_res["prefill_out"])
    save_bf16_bin(args.out_dir / "zankich_prefill_conv_state.bin", z_res["prefill_conv"])
    save_f32_bin(args.out_dir / "zankich_prefill_rec_state.bin", z_res["prefill_rec"])
    save_bf16_bin(args.out_dir / "zankich_decode_out.bin", z_res["decode_out"])
    save_bf16_bin(args.out_dir / "zankich_decode_conv_state.bin", z_res["decode_conv"])
    save_f32_bin(args.out_dir / "zankich_decode_rec_state.bin", z_res["decode_rec"])

    z_vs_bf16_prefill = metrics(z_res["prefill_out"], bf16_res["prefill_out"])
    z_vs_bf16_decode = metrics(z_res["decode_out"], bf16_res["decode_out"])
    print("PyTorch Zankich dequant vs Official BF16 prefill:", z_vs_bf16_prefill)
    print("PyTorch Zankich dequant vs Official BF16 decode:", z_vs_bf16_decode)

    # Also compute exact dynamic-per-row W8A8 oracle for GDN projections + W4A16 experts
    zankich_layer.linear_attn.in_proj_qkv = DynamicW8A8Linear(*w8a8_raw["linear_attn.in_proj_qkv"])
    zankich_layer.linear_attn.in_proj_z = DynamicW8A8Linear(*w8a8_raw["linear_attn.in_proj_z"])
    zankich_layer.linear_attn.out_proj = DynamicW8A8Linear(*w8a8_raw["linear_attn.out_proj"])
    zw_res = run_layer0_cases(zankich_layer, z_config, input_hyper, prefill_split=12)
    save_bf16_bin(args.out_dir / "zankich_w8a8_prefill_out.bin", zw_res["prefill_out"])
    save_bf16_bin(args.out_dir / "zankich_w8a8_prefill_conv_state.bin", zw_res["prefill_conv"])
    save_f32_bin(args.out_dir / "zankich_w8a8_prefill_rec_state.bin", zw_res["prefill_rec"])
    save_bf16_bin(args.out_dir / "zankich_w8a8_decode_out.bin", zw_res["decode_out"])
    zw_vs_bf16_prefill = metrics(zw_res["prefill_out"], bf16_res["prefill_out"])
    zw_vs_deq_prefill = metrics(zw_res["prefill_out"], z_res["prefill_out"])
    print("PyTorch Zankich W8A8-sim vs Zankich-Dequant prefill:", zw_vs_deq_prefill)
    print("PyTorch Zankich W8A8-sim vs Official BF16 prefill:", zw_vs_bf16_prefill)

    manifest = {
        "token_ids": token_ids,
        "batch_size": 1,
        "seq_len": 16,
        "prefill_split": 12,
        "bf16_expert0_routed_slots": bf16_e0_hits,
        "zankich_expert0_routed_slots": zankich_e0_hits,
        "pytorch_bf16_prefill_vs_decode": metrics(bf16_res["prefill_out"], bf16_res["decode_out"]),
        "pytorch_zankich_vs_bf16_prefill": z_vs_bf16_prefill,
        "pytorch_zankich_vs_bf16_decode": z_vs_bf16_decode,
        "pytorch_zankich_w8a8_vs_dequant_prefill": zw_vs_deq_prefill,
        "pytorch_zankich_w8a8_vs_bf16_prefill": zw_vs_bf16_prefill,
    }
    with open(args.out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote Layer 0 parity fixtures to {args.out_dir}")


if __name__ == "__main__":
    main()
