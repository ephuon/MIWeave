from __future__ import annotations

import json
from pathlib import Path

from mi.core.schema import ExperimentConfig


def _write_data(path: Path) -> None:
    path.write_text(json.dumps({"id": "one", "input": "safe prompt"}) + "\n")


def _config(tmp_path: Path) -> ExperimentConfig:
    data = tmp_path / "prompts.jsonl"
    _write_data(data)
    return ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "safety-neuron-tiny"},
            "environment": {
                "model": {
                    "backend": "toy",
                    "source": "toy",
                    "revision": "sft-v1",
                },
                "models": {
                    "dpo": {
                        "backend": "toy",
                        "source": "toy",
                        "revision": "dpo-v1",
                    }
                },
                "tokenizer": {"source": "inherit"},
                "data": {
                    "prompts": {
                        "source": str(data),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input"},
                    }
                },
                "runtime": {
                    "device": "cpu",
                    "dtype": "float32",
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "runs"),
                },
            },
            "steps": [
                {
                    "id": "select",
                    "operator": "select_activation_change_units",
                    "inputs": {
                        "data": "$env.data.prompts",
                        "reference_model": "$env.model",
                        "model": "$env.models.dpo",
                    },
                    "params": {
                        "token_scope": "prompt_last",
                        "selection": {"mode": "top_k", "k": 2},
                    },
                },
                {
                    "id": "patch",
                    "operator": "generate_with_unit_patch",
                    "inputs": {
                        "data": "$env.data.prompts",
                        "selection": "$steps.select.selection",
                        "guide_model": "$env.models.dpo",
                    },
                    "params": {"max_new_tokens": 2, "stop_on_eos": False},
                },
            ],
            "outputs": [
                "$steps.select.scores",
                "$steps.select.selection",
                "$steps.patch.generations",
            ],
        },
        strict=True,
    )
