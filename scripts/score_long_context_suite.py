#!/usr/bin/env python3
"""Scores the HomeEngine 128K/256K/512K long-context evaluation suite."""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

EXL3_DIR = os.environ.get("HOMEENGINE_EXL3_MODEL_DIR", "")
DEFAULT_EVAL_DIR = Path("/tmp/homeengine_long_ctx_eval")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(EXL3_DIR)
    cases = json.loads((args.eval_dir / "cases.json").read_text())

    configs = [
        ("bf16", "native"),
        ("bf16", "yarn2"),
        ("k8v2", "native"),
        ("k8v2", "yarn2"),
    ]

    records = []
    for c in cases:
        name = c["name"]
        exp = c["expected"]
        for backend, profile in configs:
            tag = f"{backend}_{profile}_{name}"
            out_p = args.eval_dir / f"out_{tag}.i32"
            meta_p = args.eval_dir / f"meta_{tag}.json"
            if not out_p.exists() or not meta_p.exists():
                continue
            ids = np.fromfile(out_p, dtype=np.int32).tolist()
            pred = tok.decode(ids, skip_special_tokens=True).strip()
            meta = json.loads(meta_p.read_text())
            exact = pred == exp
            records.append({
                **c,
                **meta,
                "config": f"{backend}+{profile}",
                "pred": pred,
                "exact_match": exact,
            })

    if not records:
        print("No completed evaluation records found.")
        return

    print("=== Detailed Case Results ===")
    for r in records:
        status = "PASS" if r["exact_match"] else "FAIL"
        print(
            f"[{r['config']:12s}] len={r['length']:6d} cat={r['category']:17s} "
            f"pos={r['position']:11s} {status} eos={str(r['eos_reached']):5s} "
            f"nf={str(r['nonfinite']):5s} exp={r['expected']!r} pred={r['pred']!r}"
        )

    # Aggregations
    by_cfg_len = defaultdict(list)
    by_cfg_cat = defaultdict(list)
    by_cfg_cond = defaultdict(list)
    by_cfg_pos = defaultdict(list)

    for r in records:
        cfg = r["config"]
        by_cfg_len[(cfg, r["length"])].append(r)
        by_cfg_cat[(cfg, r["category"], r["length"])].append(r)
        by_cfg_cond[(cfg, r["condition"], r["length"])].append(r)
        if r["category"] in ("neutral_pos", "interference"):
            by_cfg_pos[(cfg, r["position"], r["length"])].append(r)

    print("\n=== Summary by Config & Context Length ===")
    for (cfg, length), items in sorted(by_cfg_len.items(), key=lambda x: (x[0][1], x[0][0])):
        ok = sum(1 for x in items if x["exact_match"])
        eos = sum(1 for x in items if x["eos_reached"])
        nf = sum(1 for x in items if x["nonfinite"])
        pre_s = np.mean([x["prefill_tok_s"] for x in items])
        itl = np.mean([x["decode_itl_ms"] for x in items])
        vram0 = max(x["peak_gpu0_mib"] for x in items)
        vram1 = max(x["peak_gpu1_mib"] for x in items)
        print(
            f"  {cfg:12s} @ {length:6d}: exact={ok:2d}/{len(items):2d} ({100*ok/len(items):5.1f}%), "
            f"eos={eos:2d}/{len(items):2d}, nf={nf}, "
            f"prefill={pre_s:7.2f} tok/s, itl={itl:6.2f} ms, "
            f"peak_vram={vram0:.1f}/{vram1:.1f} MiB"
        )

    print("\n=== Accuracy by Category & Length ===")
    for (cfg, cat, length), items in sorted(by_cfg_cat.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
        ok = sum(1 for x in items if x["exact_match"])
        print(f"  {cfg:12s} | {cat:17s} | len={length:6d} : {ok}/{len(items)} ({100*ok/len(items):5.1f}%)")

    print("\n=== Neutral vs Competing Evidence ===")
    for (cfg, cond, length), items in sorted(by_cfg_cond.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
        ok = sum(1 for x in items if x["exact_match"])
        print(f"  {cfg:12s} | {cond:10s} | len={length:6d} : {ok}/{len(items)} ({100*ok/len(items):5.1f}%)")

    print("\n=== Positional Breakdown (neutral_pos + interference) ===")
    for (cfg, pos, length), items in sorted(by_cfg_pos.items(), key=lambda x: (x[0][2], x[0][1], x[0][0])):
        ok = sum(1 for x in items if x["exact_match"])
        print(f"  {cfg:12s} | pos={pos:6s} | len={length:6d} : {ok}/{len(items)}")

    failures = [r for r in records if not r["exact_match"]]
    if failures:
        print(f"\n=== Failed Cases ({len(failures)}) ===")
        for f in failures:
            print(
                f"  [{f['config']}] {f['name']} | exp={f['expected']!r} | pred={f['pred']!r} | eos={f['eos_reached']}"
            )

    if args.json_out:
        args.json_out.write_text(json.dumps(records, indent=2))
        print(f"\nWrote detailed results to {args.json_out}")


if __name__ == "__main__":
    main()
