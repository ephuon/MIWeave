from __future__ import annotations

import json
from pathlib import Path

import torch

from mi.core.artifacts import Artifact
from mi.core.executor import build_context
from mi.core.tensor_sidecars import save_tensor_sidecar
from mi.operators.common import (
    apply_weight_updates,
)
from tests.fixtures.common_operator_config import _config as _config
from tests.fixtures.common_operator_config import _write_records as _write_records


def test_weight_update_accepts_verified_tensor_sidecar(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll"]},
        outputs=["$steps.method.scores"],
    )
    context = build_context(config, tmp_path / "sidecar-update.yaml")
    base = context.model
    name, parameter = next(iter(base.model.named_parameters()))
    delta = torch.full_like(parameter, 0.125)
    update = Artifact(
        "WeightUpdateSet",
        {
            "base_model": base.fingerprint,
            "items": [
                {
                    "parameter": name,
                    "shape": list(delta.shape),
                    "delta": save_tensor_sidecar(context, delta, dtype="float32"),
                }
            ],
        },
    )
    serialized = update.to_dict()
    assert len(json.dumps(serialized)) < 5000
    update = Artifact.from_dict(serialized)

    edited = apply_weight_updates(context, {"updates": update}, {}, "apply")[
        "model"
    ].payload

    edited_parameter = dict(edited.model.named_parameters())[name]
    assert torch.equal(edited_parameter, parameter + delta)
    assert not torch.equal(edited_parameter, parameter)


def test_empty_weight_update_preserves_logits_and_base_model(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll"]},
        outputs=["$steps.method.scores"],
    )
    context = build_context(config, tmp_path / "empty-update.yaml")
    base = context.model
    update = Artifact(
        "WeightUpdateSet",
        {
            "base_model": base.fingerprint,
            "items": [],
            "fingerprint": "empty-update",
        },
    )
    output = apply_weight_updates(
        context,
        {"updates": update},
        {},
        "apply",
    )["model"].payload
    ids = torch.tensor([[4, 5, 6]], dtype=torch.long)
    with torch.inference_mode():
        baseline_logits = base.model(ids).logits
        edited_logits = output.model(ids).logits
    assert torch.equal(baseline_logits, edited_logits)
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            base.model.state_dict().values(),
            output.model.state_dict().values(),
            strict=True,
        )
    )
    assert base.fingerprint != output.fingerprint
