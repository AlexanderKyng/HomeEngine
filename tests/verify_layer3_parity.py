#!/usr/bin/env python3
"""Generate real-weight golden reference fixtures for Qwen3.8-Flash-Next Layer 3 (Full Attention)
using HuggingFace `Qwen4ExpTextDecoderLayer`, `Qwen4ExpTextRotaryEmbedding`, and `DynamicCache` across:
  1. Official BF16 checkpoint (`--official-dir` or `HOMEENGINE_OFFICIAL_MODEL_DIR`)
  2. Zankich checkpoint (`--zankich-dir` or `HOMEENGINE_ZANKICH_MODEL_DIR`:
     native BF16 self_attn + dequantized W4A16 g128 MoE experts)

Cases generated in `build/layer3_parity_fixtures/`:
  - Case A (T=16, prefill_split=12, 4x1 decode): full output + k_cache + v_cache + indexer_k_cache
  - Case B (T=2060, prefill_split=2056, 4x1 decode): exercises QSA Top-512 block selection beyond
    the 2048 token budget (515 complete blocks -> 512 selected + trailing ungrouped tokens)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextRotaryEmbedding,
)


DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "build" / "layer3_parity_fixtures"
LAYER_IDX = 3


def save_bf16_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.bfloat16).cpu()
    t.view(torch.uint16).numpy().tofile(path)


def save_i32_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.int32).cpu()
    t.numpy().tofile(path)


def load_text_config(model_dir: Path) -> Qwen4ExpTextConfig:
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        raw = json.load(f)
    return Qwen4ExpTextConfig(**raw["text_config"])


def load_official_layer3_state(model_dir: Path) -> dict[str, torch.Tensor]:
    prefix = f"model.language_model.layers.{LAYER_IDX}."
    state: dict[str, torch.Tensor] = {}
    for shard in (
        "model-00080-of-00131.safetensors",
        "model-00081-of-00131.safetensors",
        "model-00082-of-00131.safetensors",
    ):
        with safe_open(model_dir / shard, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                if k.startswith(prefix):
                    state[k[len(prefix) :]] = sf.get_tensor(k)
    return state


def dequantize_w4a16_g128(weight_packed: torch.Tensor, weight_scale: torch.Tensor) -> torch.Tensor:
    n, k_div8 = weight_packed.shape
    shifts = torch.arange(8, device=weight_packed.device, dtype=torch.int32) * 4
    nibbles = ((weight_packed.unsqueeze(-1) >> shifts) & 0xF).reshape(n, k_div8 * 8)
    s4 = (nibbles - 8).to(torch.float32)
    groups = (k_div8 * 8) // 128
    w = s4.reshape(n, groups, 128) * weight_scale.to(torch.float32).unsqueeze(-1)
    return w.reshape(n, k_div8 * 8).to(torch.bfloat16)


def load_zankich_layer3_dequant_state(
    model_dir: Path, device: torch.device
) -> dict[str, torch.Tensor]:
    with open(model_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
        weight_map = json.load(f)["weight_map"]

    prefix = f"model.language_model.layers.{LAYER_IDX}."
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

    # In Zankich checkpoint, Layer 3 self_attn weights are all native BF16; only MoE routed experts are W4A16.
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
    return state


def make_causal_4d_mask(
    batch_size: int,
    q_len: int,
    past_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    kv_len = past_len + q_len
    min_val = torch.finfo(dtype).min
    mask = torch.zeros((batch_size, 1, q_len, kv_len), dtype=dtype, device=device)
    if q_len > 1:
        upper = torch.triu(
            torch.full((q_len, q_len), min_val, dtype=dtype, device=device),
            diagonal=1,
        )
        mask[:, 0, :, past_len:] = upper
    return mask


@torch.no_grad()
def run_layer3_cases(
    layer: Qwen4ExpTextDecoderLayer,
    rotary_emb: Qwen4ExpTextRotaryEmbedding,
    config: Qwen4ExpTextConfig,
    input_hyper: torch.Tensor,
    prefill_split: int,
) -> dict[str, torch.Tensor]:
    bsz, total_len, _ = input_hyper.shape
    device = input_hyper.device
    dtype = input_hyper.dtype

    full_pos_ids = torch.arange(total_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    full_cos, full_sin = rotary_emb(input_hyper, full_pos_ids)

    # 1. Full prefill
    cache_prefill = DynamicCache(config=config)
    prefill_mask = make_causal_4d_mask(bsz, total_len, 0, dtype, device)
    prefill_out = layer(
        input_hyper,
        position_embeddings=(full_cos, full_sin),
        attention_mask=prefill_mask,
        past_key_values=cache_prefill,
    )
    prefill_k = cache_prefill.layers[LAYER_IDX].keys.transpose(1, 2).contiguous()
    prefill_v = cache_prefill.layers[LAYER_IDX].values.transpose(1, 2).contiguous()
    prefill_idx_k = cache_prefill.layers[LAYER_IDX].indexer_keys.contiguous()

    # 2. Chunked prefill + single-token autoregressive decode steps
    cache_dec = DynamicCache(config=config)
    chunk_mask = make_causal_4d_mask(bsz, prefill_split, 0, dtype, device)
    chunks = [
        layer(
            input_hyper[:, :prefill_split, :],
            position_embeddings=(full_cos[:, :prefill_split, :], full_sin[:, :prefill_split, :]),
            attention_mask=chunk_mask,
            past_key_values=cache_dec,
        )
    ]
    for step in range(prefill_split, total_len):
        step_mask = make_causal_4d_mask(bsz, 1, step, dtype, device)
        chunks.append(
            layer(
                input_hyper[:, step : step + 1, :],
                position_embeddings=(full_cos[:, : step + 1, :], full_sin[:, : step + 1, :]),
                attention_mask=step_mask,
                past_key_values=cache_dec,
            )
        )
    decode_out = torch.cat(chunks, dim=1)
    decode_k = cache_dec.layers[LAYER_IDX].keys.transpose(1, 2).contiguous()
    decode_v = cache_dec.layers[LAYER_IDX].values.transpose(1, 2).contiguous()
    decode_idx_k = cache_dec.layers[LAYER_IDX].indexer_keys.contiguous()

    return {
        "prefill_out": prefill_out,
        "prefill_k_cache": prefill_k,
        "prefill_v_cache": prefill_v,
        "prefill_idx_k_cache": prefill_idx_k,
        "decode_out": decode_out,
        "decode_k_cache": decode_k,
        "decode_v_cache": decode_v,
        "decode_idx_k_cache": decode_idx_k,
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


def save_case_bundle(out_dir: Path, tag: str, res: dict[str, torch.Tensor]) -> None:
    for name, tensor in res.items():
        save_bf16_bin(out_dir / f"{tag}_{name}.bin", tensor)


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
    assert config.layer_types[LAYER_IDX] in ("full_attention", "indexed_attention"), config.layer_types[LAYER_IDX]

    rotary_emb = Qwen4ExpTextRotaryEmbedding(config=config).to(device)

    with safe_open(zankich_dir / "model-00015-of-00017.safetensors", framework="pt", device="cpu") as sf:
        embed_weight = sf.get_tensor("model.language_model.embed_tokens.weight")

    # Deterministic real vocabulary sequences
    token_ids_16 = [100 + i * 17 for i in range(16)]
    token_ids_2060 = [100 + ((i * 37) % 16000) for i in range(2060)]

    input_16 = (
        embed_weight[token_ids_16]
        .to(device=device, dtype=torch.bfloat16)
        .unsqueeze(0)
        .repeat(1, 1, config.hc_count)
        .contiguous()
    )
    input_2060 = (
        embed_weight[token_ids_2060]
        .to(device=device, dtype=torch.bfloat16)
        .unsqueeze(0)
        .repeat(1, 1, config.hc_count)
        .contiguous()
    )
    save_bf16_bin(args.out_dir / "input_hyper_b1_t16.bin", input_16)
    save_bf16_bin(args.out_dir / "input_hyper_b1_t2060.bin", input_2060)
    save_i32_bin(args.out_dir / "token_ids_16.bin", torch.tensor(token_ids_16, dtype=torch.int32))
    save_i32_bin(args.out_dir / "token_ids_2060.bin", torch.tensor(token_ids_2060, dtype=torch.int32))

    manifest: dict[str, object] = {
        "layer_idx": LAYER_IDX,
        "t16_seq_len": 16,
        "t16_prefill_split": 12,
        "t2060_seq_len": 2060,
        "t2060_prefill_split": 2056,
    }

    print("Loading Official BF16 Layer 3 into HuggingFace Qwen4ExpTextDecoderLayer...")
    official_layer = Qwen4ExpTextDecoderLayer(config, layer_idx=LAYER_IDX).to(dtype=torch.bfloat16)
    official_state = load_official_layer3_state(official_dir)
    missing, unexpected = official_layer.load_state_dict(official_state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    official_layer = official_layer.to(device).eval()

    off_16 = run_layer3_cases(official_layer, rotary_emb, config, input_16, prefill_split=12)
    save_case_bundle(args.out_dir, "official_t16", off_16)
    manifest["official_t16_prefill_vs_decode"] = metrics(off_16["prefill_out"], off_16["decode_out"])
    print("HF Official T=16 prefill vs chunked+decode:", manifest["official_t16_prefill_vs_decode"])

    off_2060 = run_layer3_cases(official_layer, rotary_emb, config, input_2060, prefill_split=2056)
    save_case_bundle(args.out_dir, "official_t2060", off_2060)
    manifest["official_t2060_prefill_vs_decode"] = metrics(off_2060["prefill_out"], off_2060["decode_out"])
    print("HF Official T=2060 prefill vs chunked+decode:", manifest["official_t2060_prefill_vs_decode"])

    del official_layer, official_state
    torch.cuda.empty_cache()

    print("Loading Zankich Layer 3 (BF16 self_attn + W4A16-dequant MoE) into HuggingFace Qwen4ExpTextDecoderLayer...")
    z_config = load_text_config(zankich_dir)
    z_config._attn_implementation = "eager"
    zankich_layer = Qwen4ExpTextDecoderLayer(z_config, layer_idx=LAYER_IDX).to(dtype=torch.bfloat16)
    zankich_state = load_zankich_layer3_dequant_state(zankich_dir, device)
    missing, unexpected = zankich_layer.load_state_dict(zankich_state, strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    zankich_layer = zankich_layer.to(device).eval()

    z_16 = run_layer3_cases(zankich_layer, rotary_emb, z_config, input_16, prefill_split=12)
    save_case_bundle(args.out_dir, "zankich_t16", z_16)
    manifest["zankich_t16_prefill_vs_decode"] = metrics(z_16["prefill_out"], z_16["decode_out"])
    manifest["zankich_vs_official_t16_prefill"] = metrics(z_16["prefill_out"], off_16["prefill_out"])
    print("HF Zankich T=16 prefill vs chunked+decode:", manifest["zankich_t16_prefill_vs_decode"])
    print("HF Zankich vs Official T=16 prefill:", manifest["zankich_vs_official_t16_prefill"])

    z_2060 = run_layer3_cases(zankich_layer, rotary_emb, z_config, input_2060, prefill_split=2056)
    save_case_bundle(args.out_dir, "zankich_t2060", z_2060)
    manifest["zankich_t2060_prefill_vs_decode"] = metrics(z_2060["prefill_out"], z_2060["decode_out"])
    manifest["zankich_vs_official_t2060_prefill"] = metrics(z_2060["prefill_out"], off_2060["prefill_out"])
    print("HF Zankich T=2060 prefill vs chunked+decode:", manifest["zankich_t2060_prefill_vs_decode"])
    print("HF Zankich vs Official T=2060 prefill:", manifest["zankich_vs_official_t2060_prefill"])

    with open(args.out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote Layer 3 parity fixtures to {args.out_dir}")


if __name__ == "__main__":
    main()
