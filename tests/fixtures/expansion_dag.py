from __future__ import annotations

import json
from pathlib import Path

from mi.core.schema import ExperimentConfig


def _config(tmp_path: Path) -> ExperimentConfig:
    data = tmp_path / "records.jsonl"
    records = [
        {"id": "a", "input": "alpha", "label": "positive"},
        {"id": "b", "input": "beta", "label": "negative"},
    ]
    data.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "operator-expansion-smoke"},
            "environment": {
                "model": {"backend": "toy", "source": "toy", "revision": "builtin-v1"},
                "tokenizer": {"source": "inherit"},
                "data": {
                    "records": {
                        "source": str(data),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input", "label": "label"},
                        "groups": {"label": "label"},
                    }
                },
                "runtime": {
                    "seed": 31,
                    "device": "cpu",
                    "dtype": "float32",
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "runs"),
                },
            },
            "steps": [
                {
                    "id": "activations",
                    "operator": "score_activation_outliers",
                    "inputs": {"data": "$env.data.records"},
                    "params": {
                        "component": "layer.output",
                        "layers": [0],
                        "relative_baseline": "median",
                        "relative_multiplier": 1.0,
                        "absolute_threshold": 0.0,
                        "top_k": 2,
                        "max_outliers_per_record_layer": 2,
                    },
                },
                {
                    "id": "maps",
                    "operator": "capture_attention_maps",
                    "inputs": {"data": "$env.data.records"},
                    "params": {
                        "layers": [0],
                        "quantity": "probabilities",
                        "head_reduction": "none",
                    },
                },
                {
                    "id": "attention_outliers",
                    "operator": "score_attention_outliers",
                    "inputs": {"maps": "$steps.maps.maps"},
                    "params": {
                        "query_reduction": "max",
                        "head_aggregation": "none",
                        "threshold_rule": "sequence_fraction",
                        "key_baseline": "mean",
                        "sequence_fraction": 0.0,
                        "comparison": "ge",
                        "top_k_keys": 2,
                    },
                },
                {
                    "id": "weights",
                    "operator": "score_weight_outliers",
                    "inputs": {},
                    "params": {
                        "parameter": "mlp.output_projection",
                        "layers": [0],
                        "statistic": "entry_absolute",
                        "axis": "input",
                        "threshold_multiplier": 0.0001,
                        "top_k_per_layer": 2,
                    },
                },
            ],
            "outputs": [
                "$steps.activations.outliers",
                "$steps.attention_outliers.outliers",
                "$steps.weights.outliers",
            ],
        },
        strict=True,
    )
