#!/usr/bin/env python3
"""Persistent bridge to the checkpoint's Hugging Face tokenizers backend."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer


def main() -> None:
    checkpoint = Path(sys.argv[1])
    if not (checkpoint / "tokenizer.json").exists() and (checkpoint / "checkpoint" / "tokenizer.json").exists():
        checkpoint = checkpoint / "checkpoint"
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    # Match ExLlamaV3 encode(..., encode_special_tokens=False): spellings of
    # added tokens in user text remain ordinary text instead of token IDs.
    tokenizer.encode_special_tokens = True
    generation = json.loads((checkpoint / "generation_config.json").read_text())
    bos_id = generation.get("bos_token_id")
    eos_ids = generation.get("eos_token_id", [])
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    for line in sys.stdin:
        fields = line.rstrip("\n").split("\t", 1)
        if fields[0] == "Q":
            break
        if len(fields) != 2:
            raise ValueError("malformed tokenizer request")
        if fields[0] == "E":
            text = base64.b64decode(fields[1]).decode("utf-8")
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if bos_id is not None:
                ids.insert(0, bos_id)
            print("E\t" + ("" if bos_id is None else str(bos_id)) + "\t" +
                  ",".join(map(str, eos_ids)) + "\t" + ",".join(map(str, ids)), flush=True)
        elif fields[0] == "D":
            ids = [int(value) for value in fields[1].split(",") if value]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
            print("D\t" + encoded, flush=True)
        else:
            raise ValueError("unknown tokenizer request")


if __name__ == "__main__":
    main()
