#!/usr/bin/env python3
"""Check the native chat worker against this checkpoint's HF chat template."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer


def request(kind: str, value: dict) -> str:
    payload = base64.b64encode(json.dumps(value, ensure_ascii=False).encode()).decode()
    return f"{kind}\t{payload}\n"


def main() -> None:
    checkpoint_arg = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("HOMEENGINE_EXL3_MODEL_DIR")
    if not checkpoint_arg:
        raise SystemExit("Usage: qwen38_chat_template_test.py CHECKPOINT_DIR (or set HOMEENGINE_EXL3_MODEL_DIR)")
    checkpoint = Path(checkpoint_arg)
    if not (checkpoint / "tokenizer.json").exists() and (checkpoint / "checkpoint" / "tokenizer.json").exists():
        checkpoint = checkpoint / "checkpoint"
    worker = Path(__file__).parents[1] / "scripts/chat_tokenizer_worker.py"
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=True
    )
    messages = [{"role": "user", "content": "Bonjour"}]
    expected_initial = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )["input_ids"]
    one_user = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Autre question"}],
        tokenize=True,
        add_generation_prompt=True,
    )["input_ids"]
    marker = tokenizer.convert_tokens_to_ids("<|im_start|>")
    starts = [i for i, token in enumerate(one_user) if token == marker]
    expected_suffix = one_user[starts[1]:]
    expected_no_thinking = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )["input_ids"]
    no_thinking_user = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Autre question"}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )["input_ids"]
    no_thinking_starts = [i for i, token in enumerate(no_thinking_user) if token == marker]
    expected_no_thinking_suffix = no_thinking_user[no_thinking_starts[-2]:]

    proc = subprocess.run(
        [sys.executable, str(worker), str(checkpoint)],
        input=request("I", {"user": "Bonjour", "enable_thinking": True}) +
        request("U", {"user": "Autre question", "enable_thinking": True}) +
        request("I", {"user": "Bonjour", "enable_thinking": False}) +
        request("U", {"user": "Autre question", "enable_thinking": False}) + "Q\n",
        text=True,
        capture_output=True,
        check=True,
    )
    actual_initial = [int(token) for token in proc.stdout.splitlines()[0].split("\t")[1].split(",")]
    actual_suffix = [int(token) for token in proc.stdout.splitlines()[1].split("\t")[1].split(",")]
    actual_no_thinking = [int(token) for token in proc.stdout.splitlines()[2].split("\t")[1].split(",")]
    actual_no_thinking_suffix = [int(token) for token in proc.stdout.splitlines()[3].split("\t")[1].split(",")]
    assert actual_initial == expected_initial
    assert actual_suffix == expected_suffix
    assert actual_no_thinking == expected_no_thinking
    assert actual_no_thinking_suffix == expected_no_thinking_suffix
    assert actual_initial[0] == marker and actual_initial[0] != 248044
    assert actual_initial[-2:] == [tokenizer.convert_tokens_to_ids("<think>"), 198]
    assert actual_suffix[0] == marker
    assert actual_suffix[-2:] == [tokenizer.convert_tokens_to_ids("<think>"), 198]
    print(
        "QWEN38_CHAT_TEMPLATE_TEST_STATUS: PASS "
        f"initial_tokens={len(actual_initial)} append_tokens={len(actual_suffix)} "
        f"im_start={marker} im_end={tokenizer.convert_tokens_to_ids('<|im_end|>')}"
    )


if __name__ == "__main__":
    main()
