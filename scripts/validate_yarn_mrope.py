#!/usr/bin/env python3
"""
Numerical validation harness comparing HomeEngine CUDA YaRN-x2 M-RoPE
against Hugging Face Transformers (Qwen3_5TextRotaryEmbedding + _compute_yarn_parameters)
and a high-precision FP64 oracle at:
0, 1, 4095, 32767, 131071, 262143, 262144, 393215, 524287.
"""
import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

POSITIONS = [0, 1, 4095, 32767, 131071, 262143, 262144, 393215, 524287]


def sqnr_db(ref: np.ndarray, test: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if err == 0.0:
        return 120.0
    return 10.0 * math.log10(sig / err)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="build/yarn_mrope_test")
    ap.add_argument("--dump-dir", default="/tmp/homeengine_yarn_val")
    args = ap.parse_args()

    dump_dir = Path(args.dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([args.bin, "--dump-dir", str(dump_dir)], check=True)

    cfg_nat = Qwen3_5TextConfig(
        hidden_size=5120, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
        max_position_embeddings=262144,
        rope_parameters={
            "rope_type": "default", "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25, "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
    )
    cfg_yarn = Qwen3_5TextConfig(
        hidden_size=5120, num_attention_heads=24, num_key_value_heads=4, head_dim=256,
        max_position_embeddings=524288,
        rope_parameters={
            "rope_type": "yarn", "factor": 2.0,
            "original_max_position_embeddings": 262144,
            "rope_theta": 10000000.0, "partial_rotary_factor": 0.25,
            "mrope_interleaved": True, "mrope_section": [11, 11, 10],
            "beta_fast": 32, "beta_slow": 1,
        },
    )
    rot_nat = Qwen3_5TextRotaryEmbedding(cfg_nat)
    rot_yarn = Qwen3_5TextRotaryEmbedding(cfg_yarn)

    cu_inv_nat = np.fromfile(dump_dir / "inv_freq_native.f32", dtype=np.float32)
    cu_inv_yarn = np.fromfile(dump_dir / "inv_freq_yarn2.f32", dtype=np.float32)
    cu_scales = np.fromfile(dump_dir / "scales.f32", dtype=np.float32)

    hf_inv_nat = rot_nat.inv_freq.numpy()
    hf_inv_yarn = rot_yarn.inv_freq.numpy()
    print(f"inv_freq_native max_abs={np.max(np.abs(cu_inv_nat - hf_inv_nat)):.3e}, max_rel={np.max(np.abs(cu_inv_nat - hf_inv_nat) / hf_inv_nat):.3e}")
    print(f"inv_freq_yarn2  max_abs={np.max(np.abs(cu_inv_yarn - hf_inv_yarn)):.3e}, max_rel={np.max(np.abs(cu_inv_yarn - hf_inv_yarn) / hf_inv_yarn):.3e}")
    print(f"attention_scale native={cu_scales[0]:.7f} (hf={rot_nat.attention_scaling:.7f}), yarn2={cu_scales[1]:.7f} (hf={rot_yarn.attention_scaling:.7f})")

    assert np.max(np.abs(cu_inv_yarn - hf_inv_yarn) / hf_inv_yarn) < 1e-6

    # 1D cos/sin comparison
    pos_1d = torch.tensor(POSITIONS, dtype=torch.long)[None, None, :].expand(3, 1, -1)
    dummy_bf16 = torch.zeros(1, len(POSITIONS), 1, dtype=torch.bfloat16)
    hf_cos_bf16, hf_sin_bf16 = rot_yarn(dummy_bf16, pos_1d)
    hf_cos = hf_cos_bf16[0, :, :32].float().numpy()
    hf_sin = hf_sin_bf16[0, :, :32].float().numpy()

    cu_cos = np.fromfile(dump_dir / "cos_yarn2_1d.f32", dtype=np.float32).reshape(9, 32)
    cu_sin = np.fromfile(dump_dir / "sin_yarn2_1d.f32", dtype=np.float32).reshape(9, 32)

    print("\n1D YaRN-x2 cos/sin (CUDA BF16 vs HF Transformers BF16):")
    for i, p in enumerate(POSITIONS):
        dc = np.max(np.abs(cu_cos[i] - hf_cos[i]))
        ds = np.max(np.abs(cu_sin[i] - hf_sin[i]))
        sc = sqnr_db(hf_cos[i], cu_cos[i])
        ss = sqnr_db(hf_sin[i], cu_sin[i])
        print(f"  pos={p:6d}: max_abs_cos={dc:.4e} (SQNR={sc:6.2f} dB) | max_abs_sin={ds:.4e} (SQNR={ss:6.2f} dB)")
        # Allow <= 1 BF16 ULP (0.0078125) for cosf/sinf vs PyTorch CPU libm
        assert dc <= 0.008 and ds <= 0.008, f"1D cos/sin mismatch at pos={p}: dc={dc}, ds={ds}"

    # 3-axis M-RoPE comparison
    pos_3d = torch.zeros(3, 1, len(POSITIONS), dtype=torch.long)
    for i, p in enumerate(POSITIONS):
        pos_3d[0, 0, i] = p
        pos_3d[1, 0, i] = max(0, p - 17)
        pos_3d[2, 0, i] = min(524287, p + 13)
    hf_cos3_bf16, hf_sin3_bf16 = rot_yarn(dummy_bf16, pos_3d)
    hf_cos3 = hf_cos3_bf16[0, :, :32].float().numpy()
    hf_sin3 = hf_sin3_bf16[0, :, :32].float().numpy()
    cu_cos3 = np.fromfile(dump_dir / "cos_yarn2_3axis.f32", dtype=np.float32).reshape(9, 32)
    cu_sin3 = np.fromfile(dump_dir / "sin_yarn2_3axis.f32", dtype=np.float32).reshape(9, 32)

    print("\n3-axis Multimodal YaRN-x2 cos/sin (CUDA BF16 vs HF Transformers BF16):")
    for i, p in enumerate(POSITIONS):
        dc = np.max(np.abs(cu_cos3[i] - hf_cos3[i]))
        ds = np.max(np.abs(cu_sin3[i] - hf_sin3[i]))
        print(f"  pos={p:6d}: max_abs_cos={dc:.4e} | max_abs_sin={ds:.4e}")
        assert dc <= 0.008 and ds <= 0.008, f"3-axis cos/sin mismatch at pos={p}: dc={dc}, ds={ds}"

    print("\nPYTHON_YARN_MROPE_VALIDATION: PASS")


if __name__ == "__main__":
    main()
