#!/usr/bin/env python3
"""Generate real-weight golden reference fixtures for sequential Qwen3.8-Flash-Next
Layers 0-3 (GDN, GDN, GDN, QSA) using ExLlamaV3 on an EXL3 checkpoint
(`--exl3-dir` or `HOMEENGINE_EXL3_MODEL_DIR`).

Tests both:
  1. Case A (T=16, split=12, 4x1 single-token decode) on `input_hyper_b1_t16.bin`
  2. Case B (T=2060, split=2056, 4x1 single-token decode) on `input_hyper_b1_t2060.bin`
     (exercises Layer 3 QSA Top-512 block selection beyond the 2048 token budget)

Outputs binary fixtures for native C++20/CUDA validation in `build/layers0_3_exl3_fixtures/`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_exllamav3_root = os.environ.get("EXLLAMAV3_ROOT")
if _exllamav3_root and _exllamav3_root not in sys.path:
    sys.path.insert(0, _exllamav3_root)

from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, build_qwen4_block  # noqa: E402
from exllamav3.cache.cache import Cache  # noqa: E402
from exllamav3.cache.qsa import CacheLayer_qsa  # noqa: E402
from exllamav3.cache.recurrent_util import advance_recurrent_states, prepare_for_recurrence  # noqa: E402
from exllamav3.model.model import Model  # noqa: E402
from exllamav3.modules import GDNState  # noqa: E402
from exllamav3.modules.attn import prepare_for_attn  # noqa: E402
from exllamav3.modules.hyperconnections import GatedResidual  # noqa: E402


class FourLayerQwen4ExpModel(Model):
    def __init__(self, cfg: Qwen4ExpConfig, start_layer: int = 0, num_layers: int = 4):
        super().__init__(cfg)
        key_prefix = "model.language_model"
        self.first_block_idx = 0
        for idx in range(start_layer, start_layer + num_layers):
            self.modules.append(
                build_qwen4_block(cfg, f"{key_prefix}.layers.{idx}", idx, cfg.layer_types[idx])
            )
        self.last_kv_module_idx = len(self.modules) - 1
        GatedResidual.link_sites(self.modules)
        self.caps.update({
            "supports_tp": False,
            "recurrent_states": True,
            "linear_attn": True,
        })
        self.recurrent_state_cls = GDNState


def save_bf16_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.bfloat16).cpu()
    t.view(torch.uint16).numpy().tofile(path)


def save_f32_bin(path: Path, tensor: torch.Tensor) -> None:
    t = tensor.detach().contiguous().to(torch.float32).cpu()
    t.numpy().tofile(path)


def read_bf16_hyper(path: Path, seq_len: int, hc_count: int = 4, hidden_size: int = 2560) -> torch.Tensor:
    arr = np.fromfile(path, dtype=np.uint16)
    expected = seq_len * hc_count * hidden_size
    if arr.size != expected:
        raise ValueError(f"{path}: expected {expected} uint16 elems, got {arr.size}")
    return torch.from_numpy(arr).view(torch.bfloat16).reshape(1, seq_len, hc_count, hidden_size)


def extract_and_save_states(
    cache: Cache,
    recurrent_state: GDNState,
    total_len: int,
    out_dir: Path,
    tag: str,
) -> None:
    base_row = recurrent_state.base_row()
    for l in (0, 1, 2):
        rl = cache.recurrent_layers[(l, 0)]
        save_bf16_bin(out_dir / f"{tag}_l{l}_conv_state.bin", rl.conv_state[recurrent_state.slot])
        save_f32_bin(out_dir / f"{tag}_l{l}_rec_state.bin", rl.recurrent_state[base_row, recurrent_state.slot])

    ql = cache.layers[(3, 0)]
    k_flat = ql.k.reshape(-1, ql.k.shape[-2], ql.k.shape[-1])[:total_len]
    v_flat = ql.v.reshape(-1, ql.v.shape[-2], ql.v.shape[-1])[:total_len]
    idx_k_flat = ql.raw_k.reshape(-1, ql.raw_k.shape[-1])[:total_len]
    save_bf16_bin(out_dir / f"{tag}_l3_k_cache.bin", k_flat)
    save_bf16_bin(out_dir / f"{tag}_l3_v_cache.bin", v_flat)
    save_bf16_bin(out_dir / f"{tag}_l3_idx_k_cache.bin", idx_k_flat)


@torch.inference_mode()
def run_case(
    model: FourLayerQwen4ExpModel,
    cache_max_tokens: int,
    input_hyper_bf16: torch.Tensor,
    prefill_split: int,
    out_dir: Path,
    case_name: str,
    device: torch.device,
) -> dict:
    _, total_len, _, _ = input_hyper_bf16.shape
    cache = Cache(
        model,
        max_num_tokens=cache_max_tokens,
        layer_type=CacheLayer_qsa,
        max_batch_size=1,
        recurrent_dtype=torch.float,
    )
    for c_lyr in cache.layers.values():
        c_lyr.alloc(device)
    for r_lyr in cache.recurrent_layers.values():
        r_lyr.alloc(device)

    inp_dev = input_hyper_bf16.to(device=device)

    try:
        # 1. Full causal prefill
        t0 = time.perf_counter()
        dummy_ids = torch.zeros((1, total_len), dtype=torch.long)
        params_pre = {
            "cache": cache,
            "batch_shape": (1, cache_max_tokens),
            "past_len": 0,
            "attn_mode": "flash_attn",
        }
        prepare_for_attn(dummy_ids, params_pre)
        prepare_for_recurrence(dummy_ids, params_pre, model)

        x = inp_dev.float()
        layer_rms_pre = []
        for idx, blk in enumerate(model.modules):
            x = blk.forward(x, params_pre)
            save_bf16_bin(out_dir / f"{case_name}_prefill_l{idx}_out.bin", x)
            layer_rms_pre.append(float(x.float().pow(2).mean().sqrt().item()))
        advance_recurrent_states(dummy_ids, params_pre, model)
        torch.cuda.synchronize(device)
        prefill_sec = time.perf_counter() - t0

        extract_and_save_states(
            cache, params_pre["recurrent_states"][0], total_len, out_dir, f"{case_name}_prefill"
        )
        params_pre["recurrent_states"][0].free()

        # 2. Chunked prefill [0..prefill_split) + 1-token autoregressive decode [prefill_split..total_len)
        t1 = time.perf_counter()
        chunk_ids = torch.zeros((1, prefill_split), dtype=torch.long)
        params_dec = {
            "cache": cache,
            "batch_shape": (1, cache_max_tokens),
            "past_len": 0,
            "attn_mode": "flash_attn",
        }
        prepare_for_attn(chunk_ids, params_dec)
        prepare_for_recurrence(chunk_ids, params_dec, model)
        rs_dec = params_dec["recurrent_states"]

        layer_chunks = [[] for _ in model.modules]
        xc = inp_dev[:, :prefill_split].float()
        for idx, blk in enumerate(model.modules):
            xc = blk.forward(xc, params_dec)
            layer_chunks[idx].append(xc.to(torch.bfloat16).cpu())
        advance_recurrent_states(chunk_ids, params_dec, model)

        step_ids = torch.zeros((1, 1), dtype=torch.long)
        for pos in range(prefill_split, total_len):
            params_step = {
                "cache": cache,
                "batch_shape": (1, cache_max_tokens),
                "past_len": pos,
                "attn_mode": "flash_attn",
                "recurrent_states": rs_dec,
            }
            prepare_for_attn(step_ids, params_step)
            prepare_for_recurrence(step_ids, params_step, model)
            xs = inp_dev[:, pos : pos + 1].float()
            for idx, blk in enumerate(model.modules):
                xs = blk.forward(xs, params_step)
                layer_chunks[idx].append(xs.to(torch.bfloat16).cpu())
            advance_recurrent_states(step_ids, params_step, model)

        torch.cuda.synchronize(device)
        decode_sec = time.perf_counter() - t1

        for idx in range(len(model.modules)):
            full_dec = torch.cat(layer_chunks[idx], dim=1)
            save_bf16_bin(out_dir / f"{case_name}_decode_l{idx}_out.bin", full_dec)

        extract_and_save_states(
            cache, rs_dec[0], total_len, out_dir, f"{case_name}_decode"
        )
        rs_dec[0].free()

        return {
            "total_len": total_len,
            "prefill_split": prefill_split,
            "prefill_sec": prefill_sec,
            "chunked_decode_sec": decode_sec,
            "layer_rms_prefill": layer_rms_pre,
        }
    finally:
        for c_lyr in cache.layers.values():
            c_lyr.free()
        for r_lyr in cache.recurrent_layers.values():
            r_lyr.free()
        cache.detach_from_model(model)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exl3-dir",
        type=Path,
        default=Path(os.environ["HOMEENGINE_EXL3_MODEL_DIR"])
        if os.environ.get("HOMEENGINE_EXL3_MODEL_DIR")
        else None,
        help="Path to the EXL3 checkpoint (or set HOMEENGINE_EXL3_MODEL_DIR).",
    )
    parser.add_argument(
        "--layer0-parity-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "build" / "layer0_parity_fixtures",
    )
    parser.add_argument(
        "--layer3-parity-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "build" / "layer3_parity_fixtures",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "build" / "layers0_3_exl3_fixtures",
    )
    parser.add_argument("--skip-t2060", action="store_true")
    args = parser.parse_args()
    if args.exl3_dir is None:
        parser.error("pass --exl3-dir or set HOMEENGINE_EXL3_MODEL_DIR")

    ckpt_dir = args.exl3_dir / "checkpoint"
    if not (ckpt_dir / "config.json").exists():
        ckpt_dir = args.exl3_dir

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    cfg = Qwen4ExpConfig(str(ckpt_dir))
    model = FourLayerQwen4ExpModel(cfg, start_layer=0, num_layers=4)
    model.load(device=device, progressbar=False)

    manifest: dict = {"checkpoint": str(ckpt_dir), "cases": {}}

    t16_in = read_bf16_hyper(args.layer0_parity_dir / "input_hyper_b1_t16.bin", 16)
    manifest["cases"]["t16"] = run_case(model, 256, t16_in, 12, args.out_dir, "t16", device)
    print("Generated t16 fixtures:", manifest["cases"]["t16"])

    if not args.skip_t2060:
        t2060_path = args.layer3_parity_dir / "input_hyper_b1_t2060.bin"
        if t2060_path.exists():
            t2060_in = read_bf16_hyper(t2060_path, 2060)
            manifest["cases"]["t2060"] = run_case(
                model, 2304, t2060_in, 2056, args.out_dir, "t2060", device
            )
            print("Generated t2060 fixtures:", manifest["cases"]["t2060"])

    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    model.unload()


if __name__ == "__main__":
    main()
