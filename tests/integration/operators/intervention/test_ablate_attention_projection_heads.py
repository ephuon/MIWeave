from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mi.models.bundles import load_derived_model_bundle
from mi.operators.expansion import (
    ablate_attention_projection_heads,
)
from mi.operators.shared import runtime as shared_runtime
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.attention_heads import _head_set
from tests.fixtures.residual_writers import context as _context
from tests.fixtures.transformers_context import (
    _tiny_gpt2_context,
)

context = _context


@pytest.mark.parametrize("mode", ["zero", "scale", "head_mean"])
def test_attention_projection_ablation_edits_only_derived_copy(context, mode) -> None:
    before = snapshot_model(context.model.model)
    output = ablate_attention_projection_heads(
        context,
        {"heads": _head_set(context)},
        {"projections": ["q", "k", "v", "o"], "mode": mode, "scale_factor": 0.5},
        f"ablate-{mode}",
    )["model"]
    assert output.payload.fingerprint != context.model.fingerprint
    assert_model_unchanged(context.model.model, before)


def test_attention_projection_ablation_bundle_round_trip(context) -> None:
    output = ablate_attention_projection_heads(
        context,
        {"heads": _head_set(context)},
        {"projections": ["o"], "mode": "zero", "scale_factor": 0.0},
        "ablate-roundtrip",
    )["model"]
    loaded = load_derived_model_bundle(Path(output.storage_location), context.model)
    assert loaded.fingerprint == output.payload.fingerprint


def test_attention_projection_ablation_rejects_duplicate_heads(context) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ablate_attention_projection_heads(
            context,
            {"heads": _head_set(context, [{"layer": 0, "head": 0}, {"layer": 0, "head": 0}])},
            {"projections": ["o"], "mode": "zero", "scale_factor": 0.0},
            "ablate-dup",
        )


def test_attention_projection_ablation_rejects_wrong_provenance(context) -> None:
    heads = _head_set(context)
    heads.payload["model_fingerprint"] = "wrong"
    with pytest.raises(ValueError, match="fingerprint"):
        ablate_attention_projection_heads(
            context,
            {"heads": heads},
            {"projections": ["o"], "mode": "zero", "scale_factor": 0.0},
            "ablate-wrong",
        )


def test_attention_projection_ablation_failure_keeps_base_atomic(context, monkeypatch) -> None:
    before = snapshot_model(context.model.model)
    runtime = shared_runtime._runtime(context, {})
    monkeypatch.setattr(
        runtime,
        "attention_projection_inventory",
        lambda *args, **kwargs: [
            {"name": "missing.weight", "axis": 0, "start": 0, "stop": 1, "projection": "o"}
        ],
    )
    with pytest.raises(ValueError, match="missing"):
        ablate_attention_projection_heads(
            context,
            {"heads": _head_set(context)},
            {"projections": ["o"], "mode": "zero", "scale_factor": 0.0},
            "ablate-fail",
        )
    assert_model_unchanged(context.model.model, before)


def test_transformers_projection_ablation_changes_only_selected_gpt2_block(context) -> None:
    context = _tiny_gpt2_context(context)
    base = context.model.model.transformer.h[0].attn.c_attn.weight.detach().clone()
    heads = artifact(
        "AttentionHeadSet",
        {"heads": [{"layer": 0, "head": 1}], "model_fingerprint": context.model.fingerprint},
    )
    derived = ablate_attention_projection_heads(
        context,
        {"heads": heads},
        {"projections": ["q"], "mode": "zero", "scale_factor": 0.0},
        "gpt2-ablate",
    )["model"].payload.model
    changed = derived.transformer.h[0].attn.c_attn.weight.detach()
    assert torch.equal(changed[:, :8], base[:, :8])
    assert torch.count_nonzero(changed[:, 8:16]) == 0
    assert torch.equal(context.model.model.transformer.h[0].attn.c_attn.weight, base)
