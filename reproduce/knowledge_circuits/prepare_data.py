"""Explicit teacher-forcing conversion of prompt-only circuit records.

This creates a new resource; it never silently clips or reuses the old span/checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def append_target(record: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    target = record.get("target_token")
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target_token must be a non-empty string")
    spans = []
    result = dict(record)
    for field in ("clean_sequence", "shuffled_sequence"):
        prompt = record.get(field)
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"{field} must be a non-empty prompt")
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        joint = tokenizer.encode(prompt + target, add_special_tokens=False)
        if not prefix or joint[: len(prefix)] != prefix or len(joint) != len(prefix) + 1:
            raise ValueError(
                "target must append exactly one token without changing the prompt prefix"
            )
        result[field] = prompt + target
        spans.append([len(prefix), len(joint)])
    if spans[0] != spans[1]:
        raise ValueError("paired sequences must have identical target coordinates")
    result["answer_span"] = spans[0]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--append-target",
        action="store_true",
        required=True,
        help="explicitly declare prompt-only inputs and teacher forcing",
    )
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("output must be a new resource, not the input")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.revision)
    records = [json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    output = "".join(
        json.dumps(append_target(row, tokenizer), ensure_ascii=False, sort_keys=True) + "\n"
        for row in records
    ).encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(output)
    print(
        json.dumps(
            {
                "path": str(args.output),
                "checksum": "sha256:" + hashlib.sha256(output).hexdigest(),
                "tokenizer": args.tokenizer,
                "revision": args.revision,
                "record_count": len(records),
            }
        )
    )


if __name__ == "__main__":
    main()
