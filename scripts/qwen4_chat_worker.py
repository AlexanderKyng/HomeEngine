#!/usr/bin/env python3
"""Qwen4 chat-template + tokenizer worker for the HomeEngine OpenAI-compatible server.

Line protocol (one request per line, one response per line):
  C\t<base64 json>  apply chat template -> "C\t<csv token ids>"
      request json: {"messages": [...], "tools": [...] | null,
                    "add_generation_prompt": bool,
                    "enable_thinking": bool | null, "reasoning_effort": str | null,
                    "preserve_thinking": bool | null}
  D\t<csv ids>      decode skipping special tokens -> "D\t<base64 text>"
  R\t<csv ids>      decode keeping special tokens   -> "R\t<base64 text>"
  E\t<base64 text>  encode without special tokens  -> "E\t<csv ids>"
  Q                 quit

Tokenization/chat templating run in this python subprocess (not the inference
path); the model itself never depends on Transformers in C++.
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


def load_tokenizer(checkpoint: Path) -> AutoTokenizer:
    # Prefer the plain compat assets (TokenizersBackend + chat_template.jinja);
    # fall back to the root directory (custom Qwen4 tokenizer code).
    compat = checkpoint / "tokenizer-compat"
    if (compat / "tokenizer.json").exists() and (compat / "chat_template.jinja").exists():
        tok = AutoTokenizer.from_pretrained(compat, local_files_only=True)
        tok.chat_template = (compat / "chat_template.jinja").read_text(encoding="utf-8")
        return tok
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=True)
    if not tok.chat_template:
        template_path = checkpoint / "chat_template.jinja"
        if not template_path.exists():
            raise RuntimeError(f"checkpoint has no chat template: {template_path}")
        tok.chat_template = template_path.read_text(encoding="utf-8")
    return tok


def main() -> None:
    checkpoint = Path(sys.argv[1])
    if not (checkpoint / "tokenizer.json").exists() and (checkpoint / "checkpoint" / "tokenizer.json").exists():
        checkpoint = checkpoint / "checkpoint"
    tokenizer = load_tokenizer(checkpoint)
    if not tokenizer.chat_template:
        raise RuntimeError("tokenizer has no chat template")
    generation = json.loads((checkpoint / "generation_config.json").read_text(encoding="utf-8"))
    bos_id = generation.get("bos_token_id")
    eos_ids = generation.get("eos_token_id", [])
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]

    for line in sys.stdin:
        fields = line.rstrip("\n").split("\t", 1)
        if fields[0] == "Q":
            break
        if len(fields) != 2:
            raise ValueError("malformed request")
        cmd = fields[0]
        if cmd == "C":
            request = json.loads(base64.b64decode(fields[1]).decode("utf-8"))
            kwargs = {
                "tokenize": True,
                "add_generation_prompt": bool(request.get("add_generation_prompt", True)),
            }
            if "tools" in request and request["tools"] is not None:
                kwargs["tools"] = request["tools"]
            for key in ("enable_thinking", "reasoning_effort", "preserve_thinking"):
                if key in request and request[key] is not None:
                    kwargs[key] = request[key]
            out = tokenizer.apply_chat_template(request["messages"], **kwargs)
            ids = out["input_ids"] if hasattr(out, "__getitem__") else out
            print("C\t" + ",".join(map(str, ids)), flush=True)
        elif cmd == "D":
            ids = [int(v) for v in fields[1].split(",") if v]
            text = tokenizer.decode(ids, skip_special_tokens=True)
            print("D\t" + base64.b64encode(text.encode("utf-8")).decode("ascii"), flush=True)
        elif cmd == "R":
            ids = [int(v) for v in fields[1].split(",") if v]
            text = tokenizer.decode(ids, skip_special_tokens=False)
            print("R\t" + base64.b64encode(text.encode("utf-8")).decode("ascii"), flush=True)
        elif cmd == "E":
            text = base64.b64decode(fields[1]).decode("utf-8")
            enc = tokenizer.encode(text, add_special_tokens=False)
            ids = enc.ids if hasattr(enc, "ids") else list(enc)
            if bos_id is not None:
                ids.insert(0, bos_id)
            print("E\t" + ",".join(map(str, ids)), flush=True)
        else:
            raise ValueError(f"unknown request command {cmd!r}")


if __name__ == "__main__":
    main()
