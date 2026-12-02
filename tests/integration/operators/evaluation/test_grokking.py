from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mi.operators.expansion import (
    measure_checkpoint_series,
)
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    snapshot_model,
)
from tests.fixtures.checkpoints import (
    _checkpoint_inputs,
    _checkpoint_params,
    _run_checkpoint_series_on_tiny_transformer_lens,
)
from tests.fixtures.residual_writers import context as _context

context = _context


def test_checkpoint_series_loads_real_states_and_restores_base(context, tmp_path: Path) -> None:
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    before = snapshot_model(context.model.model)
    rows = measure_checkpoint_series(
        context,
        {"data": data, "checkpoints": manifest, "fourier_basis": basis},
        _checkpoint_params(),
        "checkpoints",
    )["measures"].payload["rows"]
    assert {row["checkpoint_step"] for row in rows} == {0, 1}
    assert all(row["checkpoint_checksum"].startswith("sha256:") for row in rows)
    assert_model_unchanged(context.model.model, before)


def test_checkpoint_series_loads_deterministic_npz_states(context, tmp_path: Path) -> None:
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    converted = []
    for item in manifest.payload["checkpoints"]:
        state = torch.load(item["path"], map_location="cpu", weights_only=True)
        path = Path(item["path"]).with_suffix(".npz")
        np.savez(path, **{name: value.detach().cpu().numpy() for name, value in state.items()})
        converted.append(
            {
                **item,
                "path": str(path),
                "checksum": f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}",
            }
        )
    npz_manifest = artifact("CheckpointSeriesManifest", {"checkpoints": converted})
    before = snapshot_model(context.model.model)

    rows = measure_checkpoint_series(
        context,
        {"data": data, "checkpoints": npz_manifest, "fourier_basis": basis},
        _checkpoint_params(["loss", "accuracy"]),
        "npz-checkpoints",
    )["measures"].payload["rows"]

    assert {row["checkpoint_step"] for row in rows} == {0, 1}
    assert_model_unchanged(context.model.model, before)


def test_checkpoint_series_emits_requested_order_per_split(context, tmp_path: Path) -> None:
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    rows = measure_checkpoint_series(
        context,
        {"data": data, "checkpoints": manifest, "fourier_basis": basis},
        _checkpoint_params(["loss", "accuracy"]),
        "checkpoints-order",
    )["measures"].payload["rows"]
    assert [(row["checkpoint_step"], row["split"], row["measure"]) for row in rows[:4]] == [
        (0, "train", "loss"),
        (0, "train", "accuracy"),
        (0, "test", "loss"),
        (0, "test", "accuracy"),
    ]


def test_checkpoint_series_computes_every_declared_fourier_measure(context, tmp_path: Path) -> None:
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    measures = [
        "loss",
        "accuracy",
        "weight_l2",
        "restricted_loss",
        "restricted_accuracy",
        "excluded_loss",
        "excluded_accuracy",
        "trig_loss",
        "trig_accuracy",
        "fourier_embedding_norm",
        "fourier_neuron_energy",
        "logit_frequency_coefficient",
    ]
    rows = measure_checkpoint_series(
        context,
        {"data": data, "checkpoints": manifest, "fourier_basis": basis},
        _checkpoint_params(measures),
        "checkpoints-all-measures",
    )["measures"].payload["rows"]
    assert {row["measure"] for row in rows} == set(measures)
    assert len(rows) == 2 * 2 * len(measures)
    assert all(math.isfinite(row["value"]) for row in rows)


def test_checkpoint_series_rejects_checksum_before_loading(context, tmp_path: Path) -> None:
    data, manifest, basis = _checkpoint_inputs(context, tmp_path, corrupt_checksum=True)
    before = snapshot_model(context.model.model)
    with pytest.raises(ValueError, match="checksum"):
        measure_checkpoint_series(
            context,
            {"data": data, "checkpoints": manifest, "fourier_basis": basis},
            _checkpoint_params(),
            "bad-checksum",
        )
    assert_model_unchanged(context.model.model, before)


def test_checkpoint_series_bad_state_shape_restores_atomically(context, tmp_path: Path) -> None:
    data, manifest, basis = _checkpoint_inputs(context, tmp_path, bad_shape=True)
    before = snapshot_model(context.model.model)
    with pytest.raises(RuntimeError):
        measure_checkpoint_series(
            context,
            {"data": data, "checkpoints": manifest, "fourier_basis": basis},
            _checkpoint_params(),
            "bad-state",
        )
    assert_model_unchanged(context.model.model, before)


def test_checkpoint_series_runs_on_tiny_transformer_lens_and_restores(
    context, tmp_path: Path
) -> None:
    _run_checkpoint_series_on_tiny_transformer_lens(context, tmp_path)
