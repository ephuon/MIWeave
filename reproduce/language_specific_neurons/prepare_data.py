"""Prepare local text inputs using the language_specific_neurons reproduction rules."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from reproduce._token_blocks import _read_jsonl, _tokenizer, _write_jsonl


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    ids = [int(value) for value in tokenizer.encode(text, add_special_tokens=False)]
    if not ids:
        raise ValueError("fixed token input contains an empty encoded record")
    return ids


def _compile_language_neurons(
    config: dict[str, Any], *, output_paths: dict[str, Path]
) -> dict[str, Any]:
    environment = config["environment"]
    tokenizer = _tokenizer(Path(environment["model"]["source"]))
    model_config = json.loads(
        (Path(environment["model"]["source"]) / "config.json").read_text(encoding="utf-8")
    )
    block_size = int(model_config.get("max_position_embeddings", 4096))
    summaries: dict[str, Any] = {}
    for dataset_name, mode in (
        ("identification_corpus", "grouped_stream"),
        ("perplexity_corpus", "record"),
    ):
        dataset = environment["data"][dataset_name]
        source = Path(dataset["source"])
        original = _read_jsonl(source)
        rows: list[dict[str, Any]] = []
        if mode == "grouped_stream":
            grouped: dict[str, list[int]] = defaultdict(list)
            order: list[str] = []
            for record in original:
                language = str(record["language"])
                if language not in grouped:
                    order.append(language)
                grouped[language].extend(_encode_no_special(tokenizer, str(record["text"])))
            for language in order:
                stream = grouped[language]
                for index, start in enumerate(range(0, len(stream), block_size)):
                    ids = stream[start : start + block_size]
                    rows.append(
                        {
                            "id": f"{language}-block-{index:04d}",
                            "language": language,
                            "input_ids": ids,
                            "attention_mask": [1] * len(ids),
                            "special_token_mask": [0] * len(ids),
                        }
                    )
        else:
            for record in original:
                ids = _encode_no_special(tokenizer, str(record["text"]))
                rows.append(
                    {
                        **record,
                        "input_ids": ids,
                        "attention_mask": [1] * len(ids),
                        "special_token_mask": [0] * len(ids),
                    }
                )
        destination = output_paths[dataset_name]
        checksum = _write_jsonl(destination, rows)
        dataset["source"] = str(destination)
        dataset["checksum"] = f"sha256:{checksum}"
        dataset["fields"] = {
            "id": "id",
            "input_ids": "input_ids",
            "attention_mask": "attention_mask",
            "special_token_mask": "special_token_mask",
            "language": "language",
        }
        dataset["tokenization"] = {
            "special_tokens": "none",
            "padding": "none",
            "overflow": {"mode": "error"},
        }
        summaries[dataset_name] = {
            "path": str(destination),
            "sha256": checksum,
            "row_count": len(rows),
            "valid_token_counts": {
                language: sum(
                    sum(row["attention_mask"]) for row in rows if row["language"] == language
                )
                for language in sorted({str(row["language"]) for row in rows})
            },
        }
    environment["tokenizer"]["max_length"] = block_size
    environment["tokenizer"]["padding_side"] = "right"
    environment["tokenizer"]["truncation_side"] = "right"
    return {
        "method": "language_neurons",
        "block_size": block_size,
        "special_tokens": "none",
        "datasets": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--score-input", type=Path, required=True)
    parser.add_argument("--score-output", type=Path, required=True)
    args = parser.parse_args()
    inputs = [args.input, args.model]
    outputs = [args.output]
    inputs.append(args.score_input)
    outputs.append(args.score_output)
    resolved_outputs = [p.resolve() for p in outputs]
    if len(set(resolved_outputs)) != len(resolved_outputs) or any(
        p.exists() or p in [v.resolve() for v in inputs] for p in resolved_outputs
    ):
        parser.error("output paths must be distinct new files, separate from the inputs")
    config = {
        "environment": {"model": {"source": str(args.model.resolve())}, "tokenizer": {}, "data": {}}
    }
    data = config["environment"]["data"]
    data["identification_corpus"] = {"source": str(args.input.resolve())}
    data["perplexity_corpus"] = {"source": str(args.score_input.resolve())}
    record = _compile_language_neurons(
        config,
        output_paths={
            "identification_corpus": args.output.resolve(),
            "perplexity_corpus": args.score_output.resolve(),
        },
    )
    print(json.dumps({"conversion": record, "environment": config["environment"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
