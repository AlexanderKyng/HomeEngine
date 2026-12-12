#!/usr/bin/env python3
"""
Generates a reproducible, deterministic long-context evaluation suite for Qwen3.8-27B
across 128K, 256K, and 512K contexts.

Categories (12 cases per length, identical structure across lengths):
1. neutral_pos (5): Neutral prose filler at begin (~3%), 25%, 50%, 75%, end (~97%).
2. interference (3): Same-format distractors + conflicting values with timestamps/revocations
   at begin (~5%), 50%, end (~95%).
3. multi_evidence (2): 3-hop directory chain across 15%/50%/85% + 3-fact net quota calculation
   across 12%/48%/88% with distractors.
4. order_sensitivity (2): Adjacent similar-ID sensor records (~50%) + distant non-chronological
   timestamped incident ordering (10%/35%/65%/90%).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

EXL3_DIR = os.environ.get("HOMEENGINE_EXL3_MODEL_DIR", "")
DEFAULT_OUT_DIR = Path("/tmp/homeengine_long_ctx_eval")

NEUTRAL_PARAGRAPHS = [
    "The coastal observatory recorded steady barometric pressure throughout the autumn morning while distant cargo vessels crossed the shipping lane toward the northern harbor. ",
    "In nineteenth-century botanical surveys, illustrators cataloged alpine ferns by altitude, soil moisture, and rock substrate across dozens of mountain valleys. ",
    "Municipal water engineers inspected the stone aqueducts each spring to clear mineral deposits and verify that sluice gates operated smoothly under seasonal runoff. ",
    "During the winter solstice, astronomers calibrated the meridian transit telescope using reference stars whose coordinates had been tabulated decades earlier. ",
    "Geologists mapping the basalt plateau noted alternating layers of volcanic ash and river gravel exposed along the eastern canyon wall. ",
    "Maritime historians compared wooden shipwright ledgers from Baltic ports to trace seasonal timber shipments and sailcloth pricing across coastal guilds. ",
]

FACILITIES = [
    "Amber", "Boreal", "Cobalt", "Delta", "Ember", "Falcon",
    "Granite", "Harbor", "Indigo", "Jasper", "Kestrel", "Lantern",
    "Marble", "Nimbus", "Opal", "Prism", "Quartz", "Raven",
    "Sable", "Topaz", "Umber", "Vertex", "Willow", "Zenith",
]


def make_filler_tokens(tokenizer, target_len: int, seed_offset: int) -> list[int]:
    if target_len <= 0:
        return []
    n = len(NEUTRAL_PARAGRAPHS)
    p0 = tokenizer.encode(NEUTRAL_PARAGRAPHS[seed_offset % n], add_special_tokens=False)
    p1 = tokenizer.encode(NEUTRAL_PARAGRAPHS[(seed_offset + 1) % n], add_special_tokens=False)
    p2 = tokenizer.encode(NEUTRAL_PARAGRAPHS[(seed_offset + 2) % n], add_special_tokens=False)
    sources = [p0, p1, p2]
    out: list[int] = []
    idx = 0
    while len(out) < target_len:
        out.extend(sources[idx % 3])
        idx += 1
    return out[:target_len]


def wrap_chat(tokenizer, user_text_prefix: str, user_text_suffix: str) -> tuple[list[int], list[int]]:
    header = tokenizer.encode(f"<|im_start|>user\n{user_text_prefix}", add_special_tokens=False)
    query = tokenizer.encode(
        f"{user_text_suffix}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        add_special_tokens=False,
    )
    return header, query


def build_neutral_pos_case(tokenizer, total_len: int, pos_label: str, frac: float, seed: int) -> dict:
    facility = FACILITIES[seed % len(FACILITIES)]
    code = f"{1000 + ((seed * 1973 + 419) % 8999):04d}"
    header, query = wrap_chat(
        tokenizer,
        "Read the following archive document carefully.\n\n",
        f"\n\nQuestion: What is the security passcode for facility {facility}? Reply with ONLY the 4-digit number.",
    )
    ev = tokenizer.encode(
        f"\n[ARCHIVE] The security passcode for facility {facility} is {code}.\n",
        add_special_tokens=False,
    )
    budget = total_len - len(header) - len(ev) - len(query)
    assert budget > 100
    pre_len = int(budget * frac)
    post_len = budget - pre_len
    tokens = (
        header
        + make_filler_tokens(tokenizer, pre_len, seed)
        + ev
        + make_filler_tokens(tokenizer, post_len, seed + 1)
        + query
    )
    return {
        "name": f"neutral_pos_{pos_label}_len{total_len}",
        "category": "neutral_pos",
        "condition": "neutral",
        "position": pos_label,
        "length": len(tokens),
        "expected": code,
        "tokens": tokens,
    }


def build_interference_case(tokenizer, total_len: int, pos_label: str, frac: float, seed: int) -> dict:
    target_fac = FACILITIES[(seed + 3) % len(FACILITIES)]
    code_1 = f"{1000 + ((seed * 1117 + 101) % 2999):04d}"
    code_2 = f"{4000 + ((seed * 1303 + 211) % 2999):04d}"
    code_final = f"{7000 + ((seed * 1607 + 307) % 2999):04d}"

    header, query = wrap_chat(
        tokenizer,
        "Read the following facility security logs carefully. Some entries are superseded or revoked by later official records.\n\n",
        f"\n\nQuestion: What is the current valid security passcode for facility {target_fac} according to the latest non-revoked official record? Reply with ONLY the 4-digit number.",
    )

    other_facs = [f for f in FACILITIES if f != target_fac][:16]
    distractors = [
        tokenizer.encode(
            f"[LOG 2026-04-{(i % 28) + 1:02d} 10:{(i * 7) % 60:02d}] The security passcode for facility {f} is {1000 + ((seed + 1) * (i + 5) * 293) % 8999:04d}.\n",
            add_special_tokens=False,
        )
        for i, f in enumerate(other_facs)
    ]

    ev_stale1 = tokenizer.encode(
        f"[LOG 2026-02-10 08:15] Initial assignment: the security passcode for facility {target_fac} is {code_1}.\n",
        add_special_tokens=False,
    )
    ev_stale2 = tokenizer.encode(
        f"[LOG 2026-05-19 14:40] Superseded: passcode {code_1} for facility {target_fac} is revoked; temporary passcode is {code_2}.\n",
        add_special_tokens=False,
    )
    ev_final = tokenizer.encode(
        f"[LOG 2026-09-03 19:20] OFFICIAL ACTIVE RECORD: previous passcodes ({code_1}, {code_2}) for facility {target_fac} are revoked; the current valid passcode for facility {target_fac} is {code_final}.\n",
        add_special_tokens=False,
    )

    # Fixed insertion fractions for stale records (0.20, 0.70); target at `frac` (0.05, 0.50, 0.95)
    events = sorted(
        [(0.20, ev_stale1), (0.70, ev_stale2), (frac, ev_final)],
        key=lambda x: x[0],
    )
    # Distribute 16 distractors across 4 intervals
    dist_groups = [distractors[0:4], distractors[4:8], distractors[8:12], distractors[12:16]]

    fixed_toks = (
        len(header)
        + len(query)
        + sum(len(d) for d in distractors)
        + len(ev_stale1)
        + len(ev_stale2)
        + len(ev_final)
    )
    budget = total_len - fixed_toks
    assert budget > 100

    p0 = int(budget * events[0][0])
    p1 = int(budget * events[1][0]) - p0
    p2 = int(budget * events[2][0]) - p0 - p1
    p3 = budget - p0 - p1 - p2

    tokens = list(header)
    for d in dist_groups[0]:
        tokens.extend(d)
    tokens.extend(make_filler_tokens(tokenizer, p0, seed))
    tokens.extend(events[0][1])
    for d in dist_groups[1]:
        tokens.extend(d)
    tokens.extend(make_filler_tokens(tokenizer, p1, seed + 1))
    tokens.extend(events[1][1])
    for d in dist_groups[2]:
        tokens.extend(d)
    tokens.extend(make_filler_tokens(tokenizer, p2, seed + 2))
    tokens.extend(events[2][1])
    for d in dist_groups[3]:
        tokens.extend(d)
    tokens.extend(make_filler_tokens(tokenizer, p3, seed + 3))
    tokens.extend(query)

    return {
        "name": f"interference_{pos_label}_len{total_len}",
        "category": "interference",
        "condition": "competing",
        "position": pos_label,
        "length": len(tokens),
        "expected": code_final,
        "tokens": tokens,
    }


def build_multi_hop_chain_case(tokenizer, total_len: int, seed: int) -> dict:
    div_name = f"Northwind-{10 + (seed % 89)}"
    bldg_name = f"Annex-{chr(65 + (seed % 20))}{(seed % 9) + 1}"
    srv_name = f"srv-vault-{100 + ((seed * 37) % 800)}"
    enc_key = f"{2000 + ((seed * 1493 + 577) % 7999):04d}"

    header, query = wrap_chat(
        tokenizer,
        "Read the following infrastructure directory carefully.\n\n",
        f"\n\nQuestion: What is the backup encryption key for Division {div_name}? Reply with ONLY the 4-digit number.",
    )
    hop1 = tokenizer.encode(f"[DIRECTORY] Division {div_name} operates out of building {bldg_name}.\n", add_special_tokens=False)
    hop2 = tokenizer.encode(f"[DIRECTORY] Building {bldg_name} routes all backups to server {srv_name}.\n", add_special_tokens=False)
    hop3 = tokenizer.encode(f"[DIRECTORY] Server {srv_name} uses backup encryption key {enc_key}.\n", add_special_tokens=False)

    distractors = []
    for i in range(8):
        d_div = f"Southgate-{20 + ((seed + i) % 70)}"
        d_bldg = f"Annex-{chr(85 - (i % 10))}{i + 1}"
        d_srv = f"srv-vault-{900 + i}"
        d_key = f"{1000 + ((seed + 1) * (i + 3) * 401) % 8999:04d}"
        distractors.append(
            tokenizer.encode(
                f"[DIRECTORY] Division {d_div} operates out of building {d_bldg}. Building {d_bldg} routes all backups to server {d_srv}. Server {d_srv} uses backup encryption key {d_key}.\n",
                add_special_tokens=False,
            )
        )

    fixed = len(header) + len(query) + len(hop1) + len(hop2) + len(hop3) + sum(len(d) for d in distractors)
    budget = total_len - fixed
    p0 = int(budget * 0.15)
    p1 = int(budget * 0.35)
    p2 = int(budget * 0.35)
    p3 = budget - p0 - p1 - p2

    tokens = (
        header
        + distractors[0] + distractors[1]
        + make_filler_tokens(tokenizer, p0, seed)
        + hop1
        + distractors[2] + distractors[3]
        + make_filler_tokens(tokenizer, p1, seed + 1)
        + hop2
        + distractors[4] + distractors[5]
        + make_filler_tokens(tokenizer, p2, seed + 2)
        + hop3
        + distractors[6] + distractors[7]
        + make_filler_tokens(tokenizer, p3, seed + 3)
        + query
    )
    return {
        "name": f"multi_hop_chain_len{total_len}",
        "category": "multi_evidence",
        "condition": "competing",
        "position": "15_50_85",
        "length": len(tokens),
        "expected": enc_key,
        "tokens": tokens,
    }


def build_multi_fact_calc_case(tokenizer, total_len: int, seed: int) -> dict:
    team = FACILITIES[(seed + 7) % len(FACILITIES)]
    a_val = 120 + (seed * 17) % 150
    b_val = 25 + (seed * 13) % 60
    c_val = 15 + (seed * 11) % 40
    net_val = str(a_val + b_val - c_val)

    header, query = wrap_chat(
        tokenizer,
        "Read the following resource allocation report carefully.\n\n",
        f"\n\nQuestion: Compute the net quota for Team {team} (base + bonus - deduction). Reply with ONLY the integer.",
    )
    f1 = tokenizer.encode(f"[ALLOCATION] Team {team} base quota is {a_val} units.\n", add_special_tokens=False)
    f2 = tokenizer.encode(f"[ALLOCATION] Team {team} bonus adjustment is +{b_val} units.\n", add_special_tokens=False)
    f3 = tokenizer.encode(f"[ALLOCATION] Team {team} maintenance deduction is -{c_val} units.\n", add_special_tokens=False)

    distractors = []
    for i in range(8):
        ot = FACILITIES[(seed + 9 + i) % len(FACILITIES)]
        if ot == team:
            ot = f"{ot}-Aux"
        distractors.append(
            tokenizer.encode(
                f"[ALLOCATION] Team {ot} base quota is {300 + i * 19} units, bonus adjustment is +{10 + i * 3} units, maintenance deduction is -{5 + i * 2} units.\n",
                add_special_tokens=False,
            )
        )

    fixed = len(header) + len(query) + len(f1) + len(f2) + len(f3) + sum(len(d) for d in distractors)
    budget = total_len - fixed
    p0 = int(budget * 0.12)
    p1 = int(budget * 0.36)
    p2 = int(budget * 0.40)
    p3 = budget - p0 - p1 - p2

    tokens = (
        header
        + distractors[0] + distractors[1]
        + make_filler_tokens(tokenizer, p0, seed)
        + f1
        + distractors[2] + distractors[3]
        + make_filler_tokens(tokenizer, p1, seed + 1)
        + f2
        + distractors[4] + distractors[5]
        + make_filler_tokens(tokenizer, p2, seed + 2)
        + f3
        + distractors[6] + distractors[7]
        + make_filler_tokens(tokenizer, p3, seed + 3)
        + query
    )
    return {
        "name": f"multi_fact_calc_len{total_len}",
        "category": "multi_evidence",
        "condition": "competing",
        "position": "12_48_88",
        "length": len(tokens),
        "expected": net_val,
        "tokens": tokens,
    }


def build_adjacent_similar_id_case(tokenizer, total_len: int, seed: int) -> dict:
    base_num = 4081 + (seed % 50)
    readings = [
        f"{1000 + ((seed * 313 + i * 719) % 8999):04d}" for i in range(6)
    ]
    ids = [
        f"SIGMA-{base_num}A",
        f"SIGMA-{base_num}B",
        f"SIGMA-{base_num + 1}A",
        f"SIGMA-{base_num + 1}B",
        f"SIGMA-{base_num + 2}A",
        f"SIGMA-{base_num + 2}B",
    ]
    target_idx = 3  # SIGMA-{base_num+1}B; preceding is idx 2 (SIGMA-{base_num+1}A)
    expected = f"{readings[target_idx]} {readings[target_idx - 1]}"

    header, query = wrap_chat(
        tokenizer,
        "Read the following telemetry log carefully, paying close attention to exact unit identifiers and record order.\n\n",
        f"\n\nQuestion: What reading was reported by Unit {ids[target_idx]}, and what reading was reported by the unit immediately preceding it in the log? Reply with ONLY the two 4-digit numbers separated by a single space (target preceding).",
    )
    block_text = "".join(
        f"[SENSOR_LOG] Unit {uid} reported reading {rd}.\n" for uid, rd in zip(ids, readings)
    )
    block = tokenizer.encode(block_text, add_special_tokens=False)

    budget = total_len - len(header) - len(block) - len(query)
    pre_len = int(budget * 0.50)
    post_len = budget - pre_len

    tokens = (
        header
        + make_filler_tokens(tokenizer, pre_len, seed)
        + block
        + make_filler_tokens(tokenizer, post_len, seed + 1)
        + query
    )
    return {
        "name": f"order_adjacent_id_len{total_len}",
        "category": "order_sensitivity",
        "condition": "competing",
        "position": "50",
        "length": len(tokens),
        "expected": expected,
        "tokens": tokens,
    }


def build_chronological_order_case(tokenizer, total_len: int, seed: int) -> dict:
    sys_name = f"Reactor-{chr(75 + (seed % 10))}{(seed % 8) + 1}"
    # 4 events placed at 10%, 35%, 65%, 90% in scrambled chronological order
    # True chronological order: idx 1 (Jan) -> idx 3 (Mar) -> idx 0 (Apr) -> idx 2 (Aug)
    codes = [
        f"EV-{chr(65 + (seed % 10))}{1 + (seed % 8)}",
        f"EV-{chr(75 + (seed % 10))}{2 + (seed % 7)}",
        f"EV-{chr(68 + (seed % 10))}{3 + (seed % 6)}",
        f"EV-{chr(80 + (seed % 10))}{4 + (seed % 5)}",
    ]
    dates = ["2026-04-12", "2026-01-05", "2026-08-22", "2026-03-18"]
    expected = f"{codes[1]} {codes[3]} {codes[0]} {codes[2]}"

    header, query = wrap_chat(
        tokenizer,
        "Read the following incident archive carefully. Entries may appear out of chronological order.\n\n",
        f"\n\nQuestion: List the four incident codes for System {sys_name} in chronological order from earliest date to latest date, separated by single spaces. Reply with ONLY the four codes.",
    )
    evs = [
        tokenizer.encode(f"[INCIDENT {d}] System {sys_name} logged incident code {c}.\n", add_special_tokens=False)
        for d, c in zip(dates, codes)
    ]

    budget = total_len - len(header) - len(query) - sum(len(e) for e in evs)
    p0 = int(budget * 0.10)
    p1 = int(budget * 0.25)
    p2 = int(budget * 0.30)
    p3 = int(budget * 0.25)
    p4 = budget - p0 - p1 - p2 - p3

    tokens = (
        header
        + make_filler_tokens(tokenizer, p0, seed)
        + evs[0]
        + make_filler_tokens(tokenizer, p1, seed + 1)
        + evs[1]
        + make_filler_tokens(tokenizer, p2, seed + 2)
        + evs[2]
        + make_filler_tokens(tokenizer, p3, seed + 3)
        + evs[3]
        + make_filler_tokens(tokenizer, p4, seed + 4)
        + query
    )
    return {
        "name": f"order_chronological_len{total_len}",
        "category": "order_sensitivity",
        "condition": "competing",
        "position": "10_35_65_90",
        "length": len(tokens),
        "expected": expected,
        "tokens": tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--lengths", type=int, nargs="+", default=[131000, 262000, 524200])
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(EXL3_DIR)

    cases_meta = []
    for l_idx, total_len in enumerate(args.lengths):
        seed_base = l_idx * 100
        suite = [
            build_neutral_pos_case(tokenizer, total_len, "begin", 0.03, seed_base + 1),
            build_neutral_pos_case(tokenizer, total_len, "25pct", 0.25, seed_base + 2),
            build_neutral_pos_case(tokenizer, total_len, "50pct", 0.50, seed_base + 3),
            build_neutral_pos_case(tokenizer, total_len, "75pct", 0.75, seed_base + 4),
            build_neutral_pos_case(tokenizer, total_len, "end", 0.97, seed_base + 5),
            build_interference_case(tokenizer, total_len, "begin", 0.05, seed_base + 11),
            build_interference_case(tokenizer, total_len, "50pct", 0.50, seed_base + 12),
            build_interference_case(tokenizer, total_len, "end", 0.95, seed_base + 13),
            build_multi_hop_chain_case(tokenizer, total_len, seed_base + 21),
            build_multi_fact_calc_case(tokenizer, total_len, seed_base + 22),
            build_adjacent_similar_id_case(tokenizer, total_len, seed_base + 31),
            build_chronological_order_case(tokenizer, total_len, seed_base + 32),
        ]
        for item in suite:
            toks = item.pop("tokens")
            pfile = args.out_dir / f"{item['name']}.i32"
            np.array(toks, dtype=np.int32).tofile(pfile)
            item["file"] = str(pfile)
            cases_meta.append(item)

    (args.out_dir / "cases.json").write_text(json.dumps(cases_meta, indent=2))
    print(f"Generated {len(cases_meta)} cases in {args.out_dir}")


if __name__ == "__main__":
    main()
