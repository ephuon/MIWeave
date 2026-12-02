from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.core.executor import build_context
from mi.core.schema import ExperimentConfig
from mi.data.token_layout import TokenLayout, TokenSpan
from mi.runtime.toy import DatasetResource, dataset_fingerprint

EXPANSION_OPERATORS = frozenset(
    {
        "ablate_attention_projection_heads",
        "activation_sharpness_decode",
        "analyze_binned_outcomes",
        "build_contrastive_mean_direction",
        "capture_attention_maps",
        "classify_generations",
        "compare_direction_geometry",
        "compute_cett_contributions",
        "direction_project_out",
        "eap.discover_circuit",
        "finetune_with_direction_intervention",
        "fit_contrastive_centroid_directions",
        "fit_contrastive_pca_direction",
        "fit_persona_directions",
        "generate_with_bounded_direction",
        "generate_with_conditional_direction",
        "generate_with_unit_intervention",
        "grokking.measure_checkpoint_series",
        "orthogonalize_residual_writers",
        "project_vocabulary",
        "reft.train_intervention",
        "score_activation_outliers",
        "score_activation_replacements",
        "score_attention_head_perturbations",
        "score_attention_outliers",
        "score_centroid_contrast",
        "score_direction_projection",
        "score_weight_outliers",
        "select_contrastive_direction",
        "select_direction_layer",
        "select_probe_ranked_candidates",
        "select_safety_heads_sahara",
        "select_sparse_probe_units",
        "select_unit_score_contrast",
    }
)

STATEFUL_EXPANSION_OPERATORS = frozenset(
    {
        "ablate_attention_projection_heads",
        "eap.discover_circuit",
        "finetune_with_direction_intervention",
        "generate_with_bounded_direction",
        "generate_with_conditional_direction",
        "generate_with_unit_intervention",
        "grokking.measure_checkpoint_series",
        "orthogonalize_residual_writers",
        "reft.train_intervention",
        "score_activation_replacements",
        "score_attention_head_perturbations",
        "select_safety_heads_sahara",
    }
)

TRANSFORMERS_BACKEND_EXECUTED_OPERATORS = frozenset(
    {
        "ablate_attention_projection_heads",
        "activation_sharpness_decode",
        "build_contrastive_mean_direction",
        "capture_attention_maps",
        "compute_cett_contributions",
        "finetune_with_direction_intervention",
        "fit_contrastive_centroid_directions",
        "fit_contrastive_pca_direction",
        "fit_persona_directions",
        "generate_with_bounded_direction",
        "generate_with_conditional_direction",
        "generate_with_unit_intervention",
        "grokking.measure_checkpoint_series",
        "orthogonalize_residual_writers",
        "project_vocabulary",
        "reft.train_intervention",
        "score_activation_outliers",
        "score_activation_replacements",
        "score_attention_head_perturbations",
        "score_centroid_contrast",
        "score_direction_projection",
        "score_weight_outliers",
        "select_contrastive_direction",
        "select_safety_heads_sahara",
    }
)

TRANSFORMER_LENS_BACKEND_EXECUTED_OPERATORS = frozenset(
    {"eap.discover_circuit", "grokking.measure_checkpoint_series"}
)


def toy_config(
    tmp_path: Path,
    records: list[dict[str, Any]] | None = None,
    *,
    device: str = "cpu",
) -> ExperimentConfig:
    records = records or [
        {"id": "a", "input": "alpha", "label": "positive", "split": "train"},
        {"id": "b", "input": "beta", "label": "negative", "split": "train"},
    ]
    data_path = tmp_path / "records.jsonl"
    data_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    return ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "expansion-conformance"},
            "environment": {
                "model": {"backend": "toy", "source": "toy", "revision": "builtin-v1"},
                "tokenizer": {"source": "inherit"},
                "data": {
                    "records": {
                        "source": str(data_path),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input", "label": "label"},
                        "groups": {"label": "label"},
                    }
                },
                "runtime": {
                    "seed": 41,
                    "device": device,
                    "dtype": "float32",
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "runs"),
                },
            },
            "steps": [
                {
                    "id": "generate",
                    "operator": "generate_text",
                    "inputs": {"data": "$env.data.records"},
                    "params": {"strategy": "greedy", "max_new_tokens": 1},
                }
            ],
            "outputs": ["$steps.generate.generations"],
        },
        strict=True,
    )


def toy_context(
    tmp_path: Path,
    records: list[dict[str, Any]] | None = None,
    *,
    device: str = "cpu",
):
    return build_context(toy_config(tmp_path, records, device=device), tmp_path / "config.yaml")


def dataset(
    context: Any,
    records: list[dict[str, Any]],
    *,
    spans: dict[str, dict[str, tuple[int, int]]] | None = None,
) -> DatasetResource:
    layouts: dict[str, tuple[TokenLayout, ...]] = {}
    for record in records:
        ids = context.tokenizer.encode(str(record.get("input", "x")), add_special_tokens=False)
        record_spans: dict[str, tuple[TokenSpan, ...]] = {
            "prompt": (TokenSpan(0, len(ids), "prompt"),)
        }
        for name, bounds in (spans or {}).get(str(record["id"]), {}).items():
            record_spans[name] = (TokenSpan(bounds[0], bounds[1], name),)
        layouts[str(record["id"])] = (
            TokenLayout(
                tuple(ids),
                tuple(1 for _ in ids),
                tuple(f"<{value}>" for value in ids),
                spans=record_spans,
                prompt_length=len(ids),
            ),
        )
    template = context.datasets["records"]
    return DatasetResource(
        "fixture",
        records,
        dataset_fingerprint(records),
        template.config,
        layouts,
    )


def paired_dataset(
    context: Any,
    records: list[dict[str, Any]],
    *,
    members: tuple[str, ...],
    spans: dict[str, dict[str, dict[str, tuple[int, int]]]] | None = None,
) -> DatasetResource:
    layouts: dict[str, dict[str, tuple[TokenLayout, ...]]] = {}
    for record in records:
        record_layouts: dict[str, tuple[TokenLayout, ...]] = {}
        for member in members:
            text = str(record[member])
            ids = context.tokenizer.encode(text, add_special_tokens=False)
            member_spans: dict[str, tuple[TokenSpan, ...]] = {
                "prompt": (TokenSpan(0, len(ids), "prompt"),)
            }
            for name, bounds in (spans or {}).get(str(record["id"]), {}).get(member, {}).items():
                member_spans[name] = (TokenSpan(bounds[0], bounds[1], name),)
            record_layouts[member] = (
                TokenLayout(
                    tuple(ids),
                    tuple(1 for _ in ids),
                    tuple(f"<{value}>" for value in ids),
                    spans=member_spans,
                    prompt_length=len(ids),
                ),
            )
        layouts[str(record["id"])] = record_layouts
    template = context.datasets["records"]
    return DatasetResource(
        "paired-fixture",
        records,
        dataset_fingerprint(records),
        template.config,
        layouts,
    )


def artifact(artifact_type: str, payload: Any, **provenance: Any) -> Artifact:
    return Artifact(artifact_type, payload, **provenance)


@dataclass(frozen=True)
class ModelSnapshot:
    training: bool
    parameters: dict[str, torch.Tensor]
    buffers: dict[str, torch.Tensor]
    gradients: dict[str, torch.Tensor | None]
    hook_count: int


def snapshot_model(model: torch.nn.Module) -> ModelSnapshot:
    return ModelSnapshot(
        training=model.training,
        parameters={name: value.detach().clone() for name, value in model.named_parameters()},
        buffers={name: value.detach().clone() for name, value in model.named_buffers()},
        gradients={
            name: None if value.grad is None else value.grad.detach().clone()
            for name, value in model.named_parameters()
        },
        hook_count=sum(
            len(module._forward_hooks) + len(module._forward_pre_hooks)
            for module in model.modules()
        ),
    )


def assert_model_unchanged(model: torch.nn.Module, before: ModelSnapshot) -> None:
    assert model.training is before.training
    assert set(dict(model.named_parameters())) == set(before.parameters)
    for name, value in model.named_parameters():
        assert torch.equal(value.detach(), before.parameters[name]), name
        expected_grad = before.gradients[name]
        if expected_grad is None:
            assert value.grad is None, name
        else:
            assert value.grad is not None and torch.equal(value.grad.detach(), expected_grad), name
    assert set(dict(model.named_buffers())) == set(before.buffers)
    for name, value in model.named_buffers():
        assert torch.equal(value.detach(), before.buffers[name]), name
    hooks = sum(
        len(module._forward_hooks) + len(module._forward_pre_hooks) for module in model.modules()
    )
    assert hooks == before.hook_count
