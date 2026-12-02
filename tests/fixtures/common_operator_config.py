from __future__ import annotations

import json
from pathlib import Path

from mi.core.schema import ExperimentConfig


def _write_records(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )


def _config(
    tmp_path: Path,
    *,
    operator: str,
    params: dict[str, object],
    outputs: list[str],
) -> ExperimentConfig:
    data_path = tmp_path / "data.jsonl"
    _write_records(data_path, [{"id": "one", "input": "abcdef"}])
    return ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": f"common-{operator}"},
            "environment": {
                "model": {
                    "backend": "transformers",
                    "source": "builtin://tiny-gpt2",
                    "revision": "builtin-v1",
                },
                "tokenizer": {"source": "inherit"},
                "data": {
                    "items": {
                        "source": str(data_path),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input"},
                    }
                },
                "runtime": {
                    "seed": 19,
                    "device": "cpu",
                    "dtype": "float32",
                    "allow_network": False,
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "runs"),
                },
            },
            "steps": [
                {
                    "id": "method",
                    "operator": operator,
                    "inputs": {"data": "$env.data.items"},
                    "params": params,
                }
            ],
            "outputs": outputs,
        },
        strict=True,
    )
