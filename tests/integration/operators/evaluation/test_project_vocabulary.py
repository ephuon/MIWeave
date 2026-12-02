from __future__ import annotations

import math

import pytest
import torch

from mi.operators.evaluation.project_vocabulary import operator as expansion
from mi.operators.evaluation.project_vocabulary.operator import (
    project_vocabulary,
)
from tests.expansion_helpers import dataset
from tests.fixtures.capture import _known_capture as _known_capture
from tests.fixtures.operator_context import context as _context

context = _context


def test_project_vocabulary_returns_sorted_probabilities(context) -> None:
    row = project_vocabulary(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "layer.output",
            "layers": [0],
            "tokens": {"mode": "last"},
            "normalization": "model_final_norm",
            "head": "model_output",
            "top_k": 3,
            "candidate_token_fields": {},
        },
        "project",
    )["projections"].payload["rows"][0]
    probabilities = [item["probability"] for item in row["top_tokens"]]
    assert probabilities == sorted(probabilities, reverse=True)
    assert len(probabilities) == 3 and math.isfinite(row["entropy_bits"])


def test_project_vocabulary_restores_runtime_dtype_before_projection(
    context, monkeypatch
) -> None:
    runtime = context.model_runtime
    assert runtime is not None
    monkeypatch.setattr(runtime, "dtype", torch.float16)
    monkeypatch.setattr(
        expansion,
        "_capture_vectors",
        lambda *args, **kwargs: _known_capture([[1.0] * 16]),
    )
    projected_dtypes = []

    def intermediate_logits(hidden: torch.Tensor) -> torch.Tensor:
        projected_dtypes.append(hidden.dtype)
        return torch.tensor([2.0, 1.0, 0.0], device=hidden.device, dtype=hidden.dtype)

    monkeypatch.setattr(runtime, "intermediate_logits", intermediate_logits)
    project_vocabulary(
        context,
        {"data": context.datasets["records"]},
        {
            "component": "layer.output",
            "layers": [0],
            "tokens": {"mode": "last"},
            "normalization": "model_final_norm",
            "head": "model_output",
            "top_k": 2,
            "candidate_token_fields": {},
        },
        "project-dtype",
    )

    assert projected_dtypes == [torch.float16]


def test_project_vocabulary_sums_candidate_mass(context) -> None:
    records = [{"id": "a", "input": "a", "tokens": [2, 3], "_groups": {}}]
    data = dataset(context, records)
    row = project_vocabulary(
        context,
        {"data": data},
        {
            "component": "layer.output",
            "layers": [0],
            "tokens": {"mode": "last"},
            "normalization": "model_final_norm",
            "head": "model_output",
            "top_k": 2,
            "candidate_token_fields": {"set": "tokens"},
        },
        "project",
    )["projections"].payload["rows"][0]
    assert 0.0 <= row["candidate_masses"]["set"] <= 1.0


def test_project_vocabulary_rejects_duplicate_candidate_tokens(context) -> None:
    data = dataset(context, [{"id": "a", "input": "a", "tokens": [2, 2]}])
    with pytest.raises(ValueError, match="duplicates"):
        project_vocabulary(
            context,
            {"data": data},
            {
                "component": "layer.output",
                "layers": [0],
                "tokens": {"mode": "last"},
                "normalization": "model_final_norm",
                "head": "model_output",
                "top_k": 2,
                "candidate_token_fields": {"set": "tokens"},
            },
            "project",
        )


def test_project_vocabulary_rejects_multitoken_candidate(context) -> None:
    data = dataset(context, [{"id": "a", "input": "a", "tokens": ["two"]}])
    with pytest.raises(ValueError, match="one token"):
        project_vocabulary(
            context,
            {"data": data},
            {
                "component": "layer.output",
                "layers": [0],
                "tokens": {"mode": "last"},
                "normalization": "model_final_norm",
                "head": "model_output",
                "top_k": 2,
                "candidate_token_fields": {"set": "tokens"},
            },
            "project",
        )
