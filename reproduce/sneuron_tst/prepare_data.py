"""Prepare local text inputs using the sneuron_tst reproduction rules."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from reproduce._token_blocks import _read_jsonl, _tokenizer, _write_jsonl


def _special_mask(tokenizer: Any, ids: list[int]) -> list[int]:
    method = getattr(tokenizer, "get_special_tokens_mask", None)
    if callable(method):
        try:
            return [int(value) for value in method(ids, already_has_special_tokens=True)]
        except (AssertionError, TypeError, ValueError):
            pass
    special_ids = {int(value) for value in tokenizer.all_special_ids}
    return [int(value in special_ids) for value in ids]


def _compile_sneuron(config: dict[str, Any], *, output_path: Path) -> dict[str, Any]:
    environment = config["environment"]
    dataset = environment["data"]["style_corpus"]
    source = Path(dataset["source"])
    tokenizer = _tokenizer(Path(environment["model"]["source"]))
    if tokenizer.eos_token_id is None:
        raise ValueError("sNeuron tokenizer has no EOS token for repository padding")
    tokenizer.pad_token = tokenizer.eos_token
    block_size = 1024
    rows = []
    for record in _read_jsonl(source):
        encoded = tokenizer(
            str(record["text"]),
            add_special_tokens=True,
            padding="max_length",
            truncation=True,
            max_length=block_size,
            return_attention_mask=True,
        )
        ids = [int(value) for value in encoded.input_ids]
        source_mask = [int(value) for value in encoded.attention_mask]
        if len(ids) != block_size or len(source_mask) != block_size:
            raise ValueError("sNeuron tokenizer did not produce a 1024-token row")
        rows.append(
            {
                **record,
                "input_ids": ids,
                # The fixed repository forwards all 1024 positions and has no
                # attention-mask input.  Preserve that exact denominator while
                # retaining the tokenizer mask as diagnostic evidence.
                "attention_mask": [1] * block_size,
                "source_attention_mask": source_mask,
                "special_token_mask": _special_mask(tokenizer, ids),
            }
        )
    destination = output_path
    checksum = _write_jsonl(destination, rows)
    dataset["source"] = str(destination)
    dataset["checksum"] = f"sha256:{checksum}"
    dataset["fields"] = {
        "id": "id",
        "input": "text",
        "input_ids": "input_ids",
        "attention_mask": "attention_mask",
        "special_token_mask": "special_token_mask",
        "style": "style",
    }
    dataset["tokenization"] = {
        "special_tokens": "none",
        "padding": "none",
        "overflow": {"mode": "error"},
    }
    environment["tokenizer"]["max_length"] = block_size
    environment["tokenizer"]["padding_side"] = str(tokenizer.padding_side)
    environment["tokenizer"]["truncation_side"] = str(tokenizer.truncation_side)
    valid: defaultdict[str, int] = defaultdict(int)
    capacity: defaultdict[str, int] = defaultdict(int)
    for row in rows:
        style = str(row["style"])
        valid[style] += sum(row["attention_mask"])
        capacity[style] += len(row["input_ids"])
    return {
        "method": "sneuron",
        "path": str(destination),
        "sha256": checksum,
        "block_size": block_size,
        "row_count": len(rows),
        "valid_token_counts": dict(valid),
        "capacity_token_counts": dict(capacity),
        "repository_counts_padding_positions": True,
        "special_tokens": "tokenizer_default",
        "padding_token_id": int(tokenizer.pad_token_id),
        "padding_side": str(tokenizer.padding_side),
        "truncation_side": str(tokenizer.truncation_side),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [args.input, args.model]
    outputs = [args.output]
    resolved_outputs = [p.resolve() for p in outputs]
    if len(set(resolved_outputs)) != len(resolved_outputs) or any(
        p.exists() or p in [v.resolve() for v in inputs] for p in resolved_outputs
    ):
        parser.error("output paths must be distinct new files, separate from the inputs")
    config = {
        "environment": {"model": {"source": str(args.model.resolve())}, "tokenizer": {}, "data": {}}
    }
    data = config["environment"]["data"]
    data["style_corpus"] = {"source": str(args.input.resolve())}
    record = _compile_sneuron(config, output_path=args.output.resolve())
    print(json.dumps({"conversion": record, "environment": config["environment"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
