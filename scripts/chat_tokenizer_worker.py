#!/usr/bin/env python3
"""Apply the checkpoint's chat template and tokenizer for the native chat CLI."""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


def main() -> None:
    checkpoint = Path(sys.argv[1])
    if not (checkpoint / "tokenizer.json").exists() and (checkpoint / "checkpoint" / "tokenizer.json").exists():
        checkpoint = checkpoint / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=True
    )
    if not tokenizer.chat_template:
        template_path = checkpoint / "chat_template.jinja"
        if not template_path.exists():
            raise RuntimeError(f"checkpoint has no chat template: {template_path}")
        tokenizer.chat_template = template_path.read_text(encoding="utf-8")
    template_path = checkpoint / "chat_template.jinja"
    if template_path.exists() and tokenizer.chat_template != template_path.read_text(encoding="utf-8"):
        raise RuntimeError("tokenizer chat template differs from checkpoint/chat_template.jinja")

    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    end_of_text = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    eos_ids = generation.get("eos_token_id", [])
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    if im_start != 248045 or im_end != 248046 or end_of_text != 248044:
        raise RuntimeError("checkpoint chat special-token IDs differ from the Qwen3.8 runtime")
    if im_end not in eos_ids or end_of_text not in eos_ids:
        raise RuntimeError("generation_config.json does not declare both chat end markers as EOS")

    for line in sys.stdin:
        fields = line.rstrip("\n").split("\t", 1)
        if fields[0] == "Q":
            break
        if len(fields) != 2:
            raise ValueError("malformed chat-tokenizer request")
        if fields[0] in ("I", "U"):
            request = json.loads(base64.b64decode(fields[1]).decode("utf-8"))
            messages = []
            if fields[0] == "I" and request.get("system"):
                messages.append({"role": "system", "content": request["system"]})
            messages.append({"role": "user", "content": request["user"]})
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=request["enable_thinking"],
            )["input_ids"]
            if fields[0] == "U":
                starts = [i for i, token in enumerate(ids) if token == im_start]
                if len(starts) < 2:
                    raise RuntimeError("checkpoint template did not produce user and assistant prefixes")
                # Keep the latest user turn and strip template-generated system instructions.
                ids = ids[starts[-2]:]
            print(fields[0] + "\t" + ",".join(map(str, ids)), flush=True)
        elif fields[0] == "D":
            ids = [int(value) for value in fields[1].split(",") if value]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
            print("D\t" + encoded, flush=True)
        else:
            raise ValueError("unknown chat-tokenizer request")


if __name__ == "__main__":
    main()
