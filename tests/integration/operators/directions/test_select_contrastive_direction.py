from __future__ import annotations

import numpy as np
import pytest
import torch

from mi.operators.directions.select_contrastive_direction import operator as expansion
from mi.operators.directions.select_contrastive_direction.operator import (
    select_contrastive_direction,
)
from tests.expansion_helpers import artifact, dataset
from tests.fixtures.capture import _known_capture as _known_capture
from tests.fixtures.residual_writers import context as _context

context = _context


def _contrast_data(context, prefix: str = "train"):
    records = [
        {
            "id": f"{prefix}-p1",
            "input": "abc",
            "label": "positive",
        },
        {
            "id": f"{prefix}-p2",
            "input": "abd",
            "label": "positive",
        },
        {
            "id": f"{prefix}-n1",
            "input": "xyz",
            "label": "negative",
        },
        {
            "id": f"{prefix}-n2",
            "input": "xyw",
            "label": "negative",
        },
    ]
    result = dataset(context, records)
    config = result.config.model_dump()
    config["pairing"] = {"mode": "labeled", "field": "label"}
    result.config = type(result.config).model_validate(config, strict=True)
    return result


def test_select_contrastive_direction_captures_all_offsets_in_one_forward_pass(
    context, monkeypatch
) -> None:
    data = _contrast_data(context)
    validation = _contrast_data(context, "validation")
    original_capture = expansion._capture_vectors
    captured_offsets = []

    def capture(*args, **kwargs):
        captured_offsets.append(kwargs.get("positions_from_end"))
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(expansion, "_capture_vectors", capture)
    outputs = select_contrastive_direction(
        context,
        {
            "train_data": data,
            "validation_data": validation,
            "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
        },
        {
            "positive_value": "positive",
            "negative_value": "negative",
            "layers": [0, 1],
            "token_offsets_from_end": [-2, -1],
            "orthogonalization": "none",
            "orthogonalization_lambda": 1.0,
            "normalize_orthogonalized": True,
            "filter_by_baseline": False,
            "filter_threshold": 0.0,
            "proxy_epsilon": 1e-8,
            "kl_epsilon": 1e-8,
            "max_kl": 100.0,
            "min_induce_score": -100.0,
            "max_source_layer_fraction": 1.0,
        },
        "select",
    )
    assert captured_offsets == [[-2, -1]]
    assert len(outputs["evaluations"].payload["rows"]) == 4
    assert sum(row["selected"] for row in outputs["evaluations"].payload["rows"]) == 1


def test_select_contrastive_direction_excludes_one_degenerate_candidate(
    context, monkeypatch
) -> None:
    data = _contrast_data(context)
    validation = _contrast_data(context, "validation")

    def capture(_ctx, _inputs, source_data, _component, layers, **_kwargs):
        rows = []
        for record in source_data.records:
            positive = "-p" in str(record["id"])
            for layer in layers:
                value = 0.0 if layer == 0 or not positive else 1.0
                rows.append(
                    {
                        "record_id": str(record["id"]),
                        "layer": layer,
                        "vectors": [torch.full((16,), value)],
                    }
                )
        return rows

    monkeypatch.setattr(expansion, "_capture_vectors", capture)
    outputs = select_contrastive_direction(
        context,
        {
            "train_data": data,
            "validation_data": validation,
            "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
        },
        {
            "positive_value": "positive",
            "negative_value": "negative",
            "layers": [0, 1],
            "token_offsets_from_end": [-1],
            "orthogonalization": "none",
            "orthogonalization_lambda": 1.0,
            "normalize_orthogonalized": False,
            "filter_by_baseline": False,
            "filter_threshold": 0.0,
            "proxy_epsilon": 1e-8,
            "kl_epsilon": 1e-8,
            "max_kl": 100.0,
            "min_induce_score": -100.0,
            "max_source_layer_fraction": 1.0,
        },
        "select",
    )

    rows = outputs["evaluations"].payload["rows"]
    assert rows[0] == {
        "layer": 0,
        "token_offset_from_end": -1,
        "direction_norm": 0.0,
        "bypass_score": 0.0,
        "induce_score": 0.0,
        "kl_score": 0.0,
        "eligible": False,
        "exclusion_reasons": ["degenerate_direction"],
        "selected": False,
    }
    assert rows[1]["selected"] is True


def test_select_contrastive_direction_orthogonalizes_nuisance(context) -> None:
    data = _contrast_data(context)
    validation = _contrast_data(context, "validation")
    nuisance_records = [
        dict(record, _groups={"class": "np" if "p" in record["id"] else "nn"})
        for record in data.records
    ]
    nuisance = dataset(context, nuisance_records)
    output = select_contrastive_direction(
        context,
        {
            "train_data": data,
            "nuisance_train_data": nuisance,
            "validation_data": validation,
            "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
        },
        {
            "positive_value": "positive",
            "negative_value": "negative",
            "nuisance_positive_value": "np",
            "nuisance_negative_value": "nn",
            "layers": [0],
            "token_offsets_from_end": [-1],
            "orthogonalization": "project_out_nuisance",
            "orthogonalization_lambda": 0.5,
            "normalize_orthogonalized": True,
            "filter_by_baseline": False,
            "filter_threshold": 0.0,
            "proxy_epsilon": 1e-8,
            "kl_epsilon": 1e-8,
            "max_kl": 100.0,
            "min_induce_score": -100.0,
            "max_source_layer_fraction": 1.0,
        },
        "select",
    )["direction"].payload
    assert np.linalg.norm(output["values"]) == pytest.approx(1.0)


def test_select_contrastive_direction_rejects_missing_class(context) -> None:
    data = _contrast_data(context)
    validation = _contrast_data(context, "validation")
    with pytest.raises(ValueError, match="classes are missing"):
        select_contrastive_direction(
            context,
            {
                "train_data": data,
                "validation_data": validation,
                "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
            },
            {
                "positive_value": "missing",
                "negative_value": "negative",
                "layers": [0],
                "token_offsets_from_end": [-1],
                "orthogonalization": "none",
                "orthogonalization_lambda": 1.0,
                "normalize_orthogonalized": True,
                "filter_by_baseline": False,
                "filter_threshold": 0.0,
                "proxy_epsilon": 1e-8,
                "kl_epsilon": 1e-8,
                "max_source_layer_fraction": 1.0,
            },
            "select",
        )


def test_select_contrastive_direction_rejects_too_large_offset(context) -> None:
    data = _contrast_data(context)
    validation = _contrast_data(context, "validation")
    with pytest.raises(ValueError, match="offset"):
        select_contrastive_direction(
            context,
            {
                "train_data": data,
                "validation_data": validation,
                "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
            },
            {
                "positive_value": "positive",
                "negative_value": "negative",
                "layers": [0],
                "token_offsets_from_end": [-999],
                "orthogonalization": "none",
                "orthogonalization_lambda": 1.0,
                "normalize_orthogonalized": True,
                "filter_by_baseline": False,
                "filter_threshold": 0.0,
                "proxy_epsilon": 1e-8,
                "kl_epsilon": 1e-8,
                "max_source_layer_fraction": 1.0,
            },
            "select",
        )


@pytest.mark.parametrize("training", [False, True])
def test_contrastive_candidate_failure_restores_state_and_allows_retry(
    context, monkeypatch, training
):
    from tests.expansion_helpers import assert_model_unchanged, snapshot_model

    runtime = context.model_runtime
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    original = runtime.forward

    def forward(*args, **kwargs):
        if snapshot_model(runtime.model).hook_count > before.hook_count:
            assert not runtime.model.training
            raise RuntimeError("injected candidate evaluation failure")
        return original(*args, **kwargs)

    inputs = {
        "train_data": _contrast_data(context),
        "validation_data": _contrast_data(context, "validation"),
        "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
    }
    from mi.operators.directions.select_contrastive_direction.params import (
        SelectContrastiveDirectionParams,
    )

    params = SelectContrastiveDirectionParams.model_validate(
        {
            "positive_value": "positive",
            "negative_value": "negative",
            "layers": [0],
            "token_offsets_from_end": [-1],
            "filter_by_baseline": False,
            "max_kl": 100.0,
            "min_induce_score": -100.0,
        }
    ).model_dump(exclude_none=True)
    monkeypatch.setattr(runtime, "forward", forward)
    with pytest.raises(RuntimeError, match="injected candidate evaluation failure"):
        select_contrastive_direction(context, inputs, params, "candidate")
    assert_model_unchanged(runtime.model, before)
    monkeypatch.setattr(runtime, "forward", original)
    outputs = select_contrastive_direction(context, inputs, params, "candidate")
    assert sum(row["selected"] for row in outputs["evaluations"].payload["rows"]) == 1
    assert_model_unchanged(runtime.model, before)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags


def test_select_contrastive_direction_normalizes_before_scoring_and_preserves_published_vector(
    context, monkeypatch
):
    original_replace = context.model_runtime.replace
    induction_norms = []

    def replace(coordinate, transform):
        def checked(value):
            result = transform(value)
            if transform.__name__ == "add":
                induction_norms.append(float((result[0, -1] - value[0, -1]).norm()))
            return result

        return original_replace(coordinate, checked)

    monkeypatch.setattr(context.model_runtime, "replace", replace)
    outputs = select_contrastive_direction(
        context,
        {
            "train_data": _contrast_data(context),
            "validation_data": _contrast_data(context, "validation"),
            "target_tokens": artifact("TokenSet", {"token_ids": [2]}),
        },
        {
            "positive_value": "positive",
            "negative_value": "negative",
            "layers": [0, 1],
            "token_offsets_from_end": [-2, -1],
            "orthogonalization": "none",
            "orthogonalization_lambda": 1.0,
            "normalize_orthogonalized": True,
            "filter_by_baseline": False,
            "filter_threshold": 0.0,
            "proxy_epsilon": 1e-8,
            "kl_epsilon": 1e-8,
            "max_kl": 100.0,
            "min_induce_score": None,
            "max_source_layer_fraction": 1.0,
        },
        "select",
    )
    assert induction_norms
    assert induction_norms == pytest.approx([1.0] * len(induction_norms), abs=1e-6)
    assert torch.tensor(outputs["direction"].payload["values"]).norm().item() == pytest.approx(1.0)
