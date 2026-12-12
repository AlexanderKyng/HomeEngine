#!/usr/bin/env python3
"""
Generates reproducible tokenized prompts and HF Transformers reference logits
for Qwen3.8-27B YaRN-x2 validation:
1. Short-context HF BF16 reference (Native vs YaRN-x2)
2. Long-context retrieval with same-format distractors & conflicting records
   (early, middle, late) + multi-evidence multi-step reasoning at 128K, 256K, 384K, 512K.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

EXL3_DIR = os.environ.get("HOMEENGINE_EXL3_MODEL_DIR", "")
BF16_DIR = os.environ.get("HOMEENGINE_OFFICIAL_MODEL_DIR", "")
OUT_DIR = Path("/tmp/homeengine_yarn_eval")


def make_filler_tokens(tokenizer, target_len: int, seed_offset: int = 0) -> list[int]:
    # Neutral varied prose (non-competing with vault/sector codes)
    paragraphs = [
        "The coastal observatory recorded steady barometric pressure throughout the autumn morning while distant cargo vessels crossed the shipping lane toward the northern harbor. ",
        "In nineteenth-century botanical surveys, illustrators cataloged alpine ferns by altitude, soil moisture, and rock substrate across dozens of mountain valleys. ",
        "Municipal water engineers inspected the stone aqueducts each spring to clear mineral deposits and verify that sluice gates operated smoothly under seasonal runoff. ",
        "During the winter solstice, astronomers calibrated the meridian transit telescope using reference stars whose coordinates had been tabulated decades earlier. ",
    ]
    base_ids = tokenizer.encode(paragraphs[seed_offset % len(paragraphs)], add_special_tokens=False)
    alt_ids = tokenizer.encode(paragraphs[(seed_offset + 1) % len(paragraphs)], add_special_tokens=False)
    out = []
    block = 0
    while len(out) < target_len:
        src = base_ids if (block % 2 == 0) else alt_ids
        out.extend(src)
        block += 1
    return out[:target_len]


def build_needle_prompt(tokenizer, total_len: int, depth: str, case_id: int) -> tuple[list[int], str, str]:
    """
    Builds a prompt of approximately `total_len` tokens with:
    - 6 same-format distractors for other sectors
    - 1 conflicting/rival statement (an outdated code for the target sector followed by an updated code, OR vice versa)
    - Target evidence placed at `early` (~10%), `middle` (~50%), or `late` (~88%)
    """
    sectors = ["Amber", "Boreal", "Cobalt", "Delta", "Ember", "Falcon", "Granite", "Harbor"]
    target_sector = sectors[case_id % len(sectors)]
    old_code = f"{1000 + (case_id * 137) % 8000}"
    new_code = f"{2000 + (case_id * 293 + 71) % 7999}"
    if new_code == old_code:
        new_code = str(int(old_code) + 11)

    header = tokenizer.encode(
        "<|im_start|>user\nRead the following archive logs carefully. Note that some entries are later superseded by official corrections.\n\n",
        add_special_tokens=False,
    )
    query = tokenizer.encode(
        f"\n\nQuestion: What is the current valid vault code for sector {target_sector}? Reply with ONLY the 4-digit number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )

    # Same-format distractors
    distractors = []
    for idx, sec in enumerate(sectors):
        if sec == target_sector:
            continue
        code = f"{3000 + ((case_id + 1) * (idx + 3) * 97) % 6999}"
        distractors.append(
            tokenizer.encode(f"[LOG] The vault code for sector {sec} is {code}.\n", add_special_tokens=False)
        )

    stale_ev = tokenizer.encode(
        f"[LOG] Initial record: the vault code for sector {target_sector} is {old_code}.\n",
        add_special_tokens=False,
    )
    final_ev = tokenizer.encode(
        f"[OFFICIAL UPDATE] Correction: the previous code {old_code} for sector {target_sector} is revoked; the current valid vault code for sector {target_sector} is {new_code}.\n",
        add_special_tokens=False,
    )

    body_budget = total_len - len(header) - len(query) - sum(len(d) for d in distractors) - len(stale_ev) - len(final_ev)
    assert body_budget > 100, f"budget too small: {body_budget}"

    frac = {"early": 0.10, "middle": 0.50, "late": 0.88}[depth]
    ev_pos = int(body_budget * frac)
    stale_pos = max(32, ev_pos // 2)

    # Assemble body with distractors spread across early/mid/late
    seg1 = make_filler_tokens(tokenizer, stale_pos, seed_offset=case_id)
    seg2 = make_filler_tokens(tokenizer, max(16, ev_pos - stale_pos), seed_offset=case_id + 1)
    seg3 = make_filler_tokens(tokenizer, max(16, body_budget - stale_pos - len(seg2)), seed_offset=case_id + 2)

    tokens = list(header)
    tokens.extend(distractors[0])
    tokens.extend(seg1)
    tokens.extend(stale_ev)
    tokens.extend(distractors[1])
    tokens.extend(distractors[2])
    tokens.extend(seg2)
    tokens.extend(final_ev)
    tokens.extend(distractors[3])
    tokens.extend(distractors[4])
    tokens.extend(distractors[5])
    tokens.extend(seg3)
    tokens.extend(query)

    return tokens, new_code, f"distractor_conflict_{depth}_len{total_len}"


def build_multi_evidence_prompt(tokenizer, total_len: int, case_id: int) -> tuple[list[int], str, str]:
    a_val = 12 + (case_id * 7) % 30
    b_val = 25 + (case_id * 11) % 40
    expected = str(a_val + b_val)

    header = tokenizer.encode(
        "<|im_start|>user\nYou will read a long report containing two independent numerical parameters, Alpha and Beta, plus unrelated notes.\n\n",
        add_special_tokens=False,
    )
    ev_a = tokenizer.encode(f"[PARAMETER] The value of Alpha is {a_val}.\n", add_special_tokens=False)
    ev_b = tokenizer.encode(f"[PARAMETER] The value of Beta is {b_val}.\n", add_special_tokens=False)
    distractor = tokenizer.encode("[NOTE] The value of Gamma is 999 and Delta is 888.\n", add_special_tokens=False)
    query = tokenizer.encode(
        "\n\nQuestion: Compute Alpha + Beta. Reply with ONLY the integer sum.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )

    budget = total_len - len(header) - len(ev_a) - len(ev_b) - len(distractor) - len(query)
    p1 = int(budget * 0.15)
    p2 = int(budget * 0.65)
    p3 = budget - p1 - p2

    tokens = list(header)
    tokens.extend(make_filler_tokens(tokenizer, p1, seed_offset=case_id))
    tokens.extend(ev_a)
    tokens.extend(distractor)
    tokens.extend(make_filler_tokens(tokenizer, p2, seed_offset=case_id + 1))
    tokens.extend(ev_b)
    tokens.extend(make_filler_tokens(tokenizer, p3, seed_offset=case_id + 2))
    tokens.extend(query)
    return tokens, expected, f"multi_hop_sum_len{total_len}"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(EXL3_DIR)

    # 1. Short prompt for HF BF16 reference comparison (Native vs YaRN-x2)
    short_text = (
        "<|im_start|>user\nExplain in one sentence why RoPE scaling preserves high frequencies."
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    short_ids = tokenizer.encode(short_text, add_special_tokens=False)
    np.array(short_ids, dtype=np.int32).tofile(OUT_DIR / "short_prompt.i32")
    print(f"Short prompt len: {len(short_ids)}")

    # Compute HF BF16 reference logits for Native and YaRN-x2 (load once, swap rotary_emb)
    cfg = Qwen3_5Config.from_pretrained(BF16_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        BF16_DIR, config=cfg, torch_dtype=torch.bfloat16, device_map="auto",
        max_memory={0: "18GiB", 1: "18GiB", "cpu": "64GiB"},
    )
    model.eval()
    for mode in ("native", "yarn2"):
        if mode == "yarn2":
            cfg.text_config.max_position_embeddings = 524288
            cfg.text_config.rope_parameters = {
                "rope_type": "yarn",
                "factor": 2.0,
                "original_max_position_embeddings": 262144,
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
                "beta_fast": 32,
                "beta_slow": 1,
            }
            rot_dev = next(model.model.rotary_emb.buffers()).device
            model.model.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg.text_config).to(rot_dev)
        with torch.no_grad():
            inp = torch.tensor([short_ids], dtype=torch.long, device=model.device)
            out = model(input_ids=inp)
            logits = out.logits[0, -1, :].float().cpu().numpy()
        logits.tofile(OUT_DIR / f"hf_{mode}_short_logits.f32")
        top5 = np.argsort(logits)[-5:][::-1]
        print(f"HF {mode} top5 ids: {top5.tolist()} -> {[tokenizer.decode([int(t)]) for t in top5]}")
    del model
    torch.cuda.empty_cache()

    # 2. Long-context test cases
    cases = []
    # Overlapping 128K & 256K (for Native vs YaRN-x2 comparison) + 384K & 512K (YaRN-x2)
    configs = [
        (131000, "early", 0),
        (131000, "middle", 1),
        (131000, "late", 2),
        (262000, "early", 3),
        (262000, "middle", 4),
        (262000, "late", 5),
        (393000, "early", 6),
        (393000, "middle", 7),
        (393000, "late", 8),
        (512000, "early", 9),
        (512000, "middle", 10),
        (512000, "late", 11),
    ]
    for length, depth, cid in configs:
        toks, exp, name = build_needle_prompt(tokenizer, length, depth, cid)
        pfile = OUT_DIR / f"{name}.i32"
        np.array(toks, dtype=np.int32).tofile(pfile)
        cases.append({"name": name, "length": len(toks), "expected": exp, "file": str(pfile)})

    for idx, length in enumerate([131000, 262000, 393000, 512000]):
        toks, exp, name = build_multi_evidence_prompt(tokenizer, length, idx + 20)
        pfile = OUT_DIR / f"{name}.i32"
        np.array(toks, dtype=np.int32).tofile(pfile)
        cases.append({"name": name, "length": len(toks), "expected": exp, "file": str(pfile)})

    (OUT_DIR / "cases.json").write_text(json.dumps(cases, indent=2))
    print(f"Generated {len(cases)} long-context cases in {OUT_DIR}")


if __name__ == "__main__":
    main()
