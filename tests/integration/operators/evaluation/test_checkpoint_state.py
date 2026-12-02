import hashlib
import math
from types import SimpleNamespace

import pytest
import torch

from mi.operators.evaluation.grokking import operator
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.checkpoints import _checkpoint_inputs, _checkpoint_params


@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "second_load", "second_forward", "artifact"])
def test_checkpoint_restores_full_state_on_success_failure_and_retry(
    tmp_path, monkeypatch, training, stage
):
    context = toy_context(tmp_path)
    model = context.model.model
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    inputs = {"data": data, "checkpoints": manifest, "fourier_basis": basis}
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.full_like(parameter, 0.5)
    before = snapshot_model(model)
    requires_grad = [parameter.requires_grad for parameter in model.parameters()]
    with monkeypatch.context() as patch:
        if stage == "second_load":
            original = torch.load
            calls = 0

            def fail(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise RuntimeError("injected checkpoint load failure")
                return original(*args, **kwargs)

            patch.setattr(operator.torch, "load", fail)
        elif stage == "second_forward":
            original = context.model_runtime.forward
            calls = 0

            def fail(*args, **kwargs):
                nonlocal calls
                calls += 1
                result = original(*args, **kwargs)
                if calls == len(data.records) + 1:
                    raise RuntimeError("injected checkpoint forward failure")
                return result

            patch.setattr(context.model_runtime, "forward", fail)
        elif stage == "artifact":

            def fail(*args, **kwargs):
                raise RuntimeError("injected checkpoint artifact failure")

            patch.setattr(operator, "_artifact", fail)
        if stage == "success":
            assert operator.measure_checkpoint_series(
                context, inputs, _checkpoint_params(), "check"
            )["measures"].payload["rows"]
        else:
            with pytest.raises(RuntimeError, match="injected checkpoint"):
                operator.measure_checkpoint_series(context, inputs, _checkpoint_params(), "check")
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == requires_grad
    result = operator.measure_checkpoint_series(context, inputs, _checkpoint_params(), "retry")
    assert {row["checkpoint_step"] for row in result["measures"].payload["rows"]} == {0, 1}
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == requires_grad


@pytest.mark.parametrize("invalid", ["second_checksum", "basis", "frequencies", "duplicate_step"])
def test_checkpoint_preflight_rejects_invalid_inputs_before_any_load(
    tmp_path, monkeypatch, invalid
):
    context = toy_context(tmp_path)
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    params = _checkpoint_params()
    if invalid == "second_checksum":
        manifest.payload["checkpoints"][1]["checksum"] = "sha256:" + "0" * 64
    elif invalid == "basis":
        basis.payload["matrix"][0][0] = 2
    elif invalid == "frequencies":
        params["key_frequencies"] = [1, 1]
    else:
        manifest.payload["checkpoints"][1]["step"] = 0
    before = snapshot_model(context.model.model)

    def forbidden(*args, **kwargs):
        pytest.fail("preflight must validate all sidecars and scientific inputs before loading")

    monkeypatch.setattr(context.model.model, "load_state_dict", forbidden)
    with pytest.raises(ValueError):
        operator.measure_checkpoint_series(
            context,
            {"data": data, "checkpoints": manifest, "fourier_basis": basis},
            params,
            "invalid",
        )
    assert_model_unchanged(context.model.model, before)


def test_checkpoint_fourier_projection_matches_analytic_modes(tmp_path, monkeypatch):
    context = toy_context(tmp_path)
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    columns = [[1 / math.sqrt(5)] * 5]
    for frequency in [1, 2]:
        columns.extend(
            [
                [math.sqrt(2 / 5) * math.cos(2 * math.pi * frequency * x / 5) for x in range(5)],
                [math.sqrt(2 / 5) * math.sin(2 * math.pi * frequency * x / 5) for x in range(5)],
            ]
        )
    basis.payload["matrix"] = list(map(list, zip(*columns, strict=True)))
    full = [columns[0][x] + 2 * columns[1][x] + columns[4][x] for x in range(5)]
    restricted = [columns[0][x] + 2 * columns[1][x] for x in range(5)]
    excluded = columns[4]
    logits = torch.tensor([[full]], dtype=torch.float32)
    monkeypatch.setattr(
        context.model_runtime, "forward", lambda *args, **kwargs: SimpleNamespace(logits=logits)
    )
    measures = [
        "loss",
        "restricted_loss",
        "trig_loss",
        "excluded_loss",
        "logit_frequency_coefficient",
        "fourier_neuron_energy",
    ]
    rows = operator.measure_checkpoint_series(
        context,
        {"data": data, "checkpoints": manifest, "fourier_basis": basis},
        _checkpoint_params(measures),
        "fourier",
    )["measures"].payload["rows"]
    targets = {"train": [1, 3], "test": [0, 2]}
    for row in rows:
        if row["measure"] == "logit_frequency_coefficient":
            expected = 1.0  # (|DC=1| + |cos(1)=2| + |sin(1)=0|) / 3
        elif row["measure"] == "fourier_neuron_energy":
            expected = 5 / 3
        else:
            values = {
                "loss": full,
                "restricted_loss": restricted,
                "trig_loss": restricted,
                "excluded_loss": excluded,
            }[row["measure"]]
            expected = (
                math.log(sum(math.exp(value) for value in values))
                - sum(values[t] for t in targets[row["split"]]) / 2
            )
        # The operator explicitly rounds forward logits to fp32 before CPU fp64 analysis.
        assert row["value"] == pytest.approx(expected, rel=1e-7, abs=1e-7)


def test_checkpoint_invalid_npz_after_first_checkpoint_restores_state(tmp_path):
    context = toy_context(tmp_path)
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    invalid = tmp_path / "invalid.npz"
    invalid.write_bytes(b"invalid numpy archive")
    manifest.payload["checkpoints"][1].update(
        path=str(invalid), checksum="sha256:" + hashlib.sha256(invalid.read_bytes()).hexdigest()
    )
    before = snapshot_model(context.model.model)
    with pytest.raises(ValueError):
        operator.measure_checkpoint_series(
            context,
            {"data": data, "checkpoints": manifest, "fourier_basis": basis},
            _checkpoint_params(),
            "invalid-npz",
        )
    assert_model_unchanged(context.model.model, before)
