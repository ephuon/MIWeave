import json
from pathlib import Path

from mi.core.schema import ExperimentConfig
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import OperatorRegistry, build_default_registry


def _registry() -> OperatorRegistry:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    return registry


def _config(
    data_path: Path,
    *,
    operator: str = "generate_text",
    params: dict | None = None,
    device: str = "cpu",
    cache_dir: Path | None = None,
    output_dir: Path | None = None,
) -> ExperimentConfig:
    output_port = {
        "capture_attention_maps": "maps",
        "generate_text": "generations",
        "dola.decode": "results",
    }[operator]
    return ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "validation-lifecycle"},
            "environment": {
                "model": {"backend": "toy", "source": "toy", "revision": "builtin-v1"},
                "tokenizer": {"source": "inherit"},
                "data": {
                    "items": {
                        "source": str(data_path),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input"},
                    }
                },
                "runtime": {
                    "device": device,
                    "dtype": "float32",
                    "cache_dir": str(cache_dir or data_path.parent / "cache"),
                    "output_dir": str(output_dir or data_path.parent / "output"),
                },
            },
            "steps": [
                {
                    "id": "method",
                    "operator": operator,
                    "inputs": {"data": "$env.data.items"},
                    "params": params or {"max_new_tokens": 1},
                }
            ],
            "outputs": [f"$steps.method.{output_port}"],
        },
        strict=True,
    )


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(record, sort_keys=True) for record in records) + "\n",
        encoding="utf-8",
    )
