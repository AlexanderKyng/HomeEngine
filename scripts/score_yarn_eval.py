#!/usr/bin/env python3
"""Scores HomeEngine short-context logits vs HF BF16 and long-context retrieval/reasoning outputs."""
import json
import math
import os
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

EXL3_DIR = os.environ.get("HOMEENGINE_EXL3_MODEL_DIR", "")
EVAL_DIR = Path("/tmp/homeengine_yarn_eval")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a.astype(np.float64)))
    nb = float(np.linalg.norm(b.astype(np.float64)))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def main():
    tok = AutoTokenizer.from_pretrained(EXL3_DIR)
    print("=== Short-context HF BF16 vs HomeEngine W6A8+K8V2 ===")
    for mode in ("native", "yarn2"):
        hf = np.fromfile(EVAL_DIR / f"hf_{mode}_short_logits.f32", dtype=np.float32)
        he = np.fromfile(EVAL_DIR / f"he_{mode}_short_logits.f32", dtype=np.float32)
        cos = cosine(hf, he)
        hf_top5 = set(np.argsort(hf)[-5:].tolist())
        he_top5 = set(np.argsort(he)[-5:].tolist())
        hf_top1 = int(np.argmax(hf))
        he_top1 = int(np.argmax(he))
        print(f"  {mode:6s}: cos={cos:.6f}, top1_match={hf_top1 == he_top1} ({he_top1} vs {hf_top1}), top5_overlap={len(hf_top5 & he_top5)}/5")

    hf_nat = np.fromfile(EVAL_DIR / "hf_native_short_logits.f32", dtype=np.float32)
    hf_yrn = np.fromfile(EVAL_DIR / "hf_yarn2_short_logits.f32", dtype=np.float32)
    he_nat = np.fromfile(EVAL_DIR / "he_native_short_logits.f32", dtype=np.float32)
    he_yrn = np.fromfile(EVAL_DIR / "he_yarn2_short_logits.f32", dtype=np.float32)
    print(f"  Cross-check HF(native vs yarn2) cos={cosine(hf_nat, hf_yrn):.6f} | HE(native vs yarn2) cos={cosine(he_nat, he_yrn):.6f}")

    print("\n=== Long-context Retrieval & Multi-Evidence Reasoning ===")
    cases = json.loads((EVAL_DIR / "cases.json").read_text())
    summary = {"native": [0, 0], "yarn2": [0, 0]}
    for c in cases:
        name = c["name"]
        exp = c["expected"]
        for mode in ("native", "yarn2"):
            out_p = EVAL_DIR / f"out_{mode}_{name}.i32"
            if not out_p.exists():
                continue
            ids = np.fromfile(out_p, dtype=np.int32).tolist()
            pred = tok.decode(ids, skip_special_tokens=True).strip()
            ok = exp in pred
            summary[mode][1] += 1
            if ok:
                summary[mode][0] += 1
            print(f"  [{mode:6s}] {name:38s} len={c['length']:6d} exp={exp:5s} pred={pred!r:20s} {'PASS' if ok else 'FAIL'}")

    print("\n=== Accuracy Summary ===")
    for mode, (passed, total) in summary.items():
        if total > 0:
            print(f"  {mode:6s}: {passed}/{total} ({100.0 * passed / total:.1f}%)")


if __name__ == "__main__":
    main()
