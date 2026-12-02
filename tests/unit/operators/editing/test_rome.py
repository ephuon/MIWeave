import pytest
import torch

from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.operators.editing.rome.operator import (
    _log_probs_at_position,
    _optimize_delta,
    _preservation_kl,
    _rome_preconditioned_key,
)
from tests.fixtures.editing import _toy_runtime


def test_rome_preconditioning_matches_fixed_official_inverse_order() -> None:
    moment = torch.tensor([[2.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    key = torch.tensor([2.0, 1.0], dtype=torch.float32)
    expected = torch.tensor([2**-0.5, 2**-0.5], dtype=torch.float32)

    repository = _rome_preconditioned_key(moment, key, "repository_inverse")
    stable = _rome_preconditioned_key(moment, key, "stable_solve")
    assert torch.equal(repository, expected)
    assert not torch.equal(repository, stable)


def test_rome_repository_preconditioning_uses_inverse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False
    inverse = torch.inverse

    def recorded_inverse(moment: torch.Tensor) -> torch.Tensor:
        nonlocal called
        called = True
        return inverse(moment)

    def forbidden_solve(*_args, **_kwargs):
        raise AssertionError("repository_inverse must not call solve")

    monkeypatch.setattr(torch, "inverse", recorded_inverse)
    monkeypatch.setattr(torch.linalg, "solve", forbidden_solve)
    _rome_preconditioned_key(torch.eye(2), torch.ones(2), "repository_inverse")
    assert called


def test_rome_repository_preconditioning_rejects_singular_moment() -> None:
    with pytest.raises(ValueError, match="numerically unsafe"):
        _rome_preconditioned_key(torch.zeros(2, 2), torch.ones(2), "repository_inverse")


def test_rome_preconditioning_rejects_unknown_solver() -> None:
    with pytest.raises(ValueError, match="unsupported ROME"):
        _rome_preconditioned_key(torch.eye(2), torch.ones(2), "unknown")


def test_preservation_distribution_uses_subject_lookup_position() -> None:
    logits = torch.tensor([[[3.0, -1.0], [-2.0, 4.0], [7.0, 0.5]]], dtype=torch.float64)
    observed = _log_probs_at_position(logits, 1)
    expected = torch.log_softmax(logits[0, 1], dim=-1)
    final_token = torch.log_softmax(logits[0, -1], dim=-1)
    assert torch.equal(observed, expected)
    assert not torch.equal(observed, final_token)


def test_preservation_kl_matches_official_edited_clean_direction() -> None:
    clean_log = torch.log_softmax(torch.tensor([2.0, 0.0, -1.0]), dim=-1)
    edited_log = torch.log_softmax(torch.tensor([-0.5, 2.5, 0.25]), dim=-1)
    observed = _preservation_kl(clean_log, edited_log)
    expected = torch.sum(edited_log.exp() * (edited_log - clean_log))
    reverse = torch.sum(clean_log.exp() * (clean_log - edited_log))
    assert torch.allclose(observed, expected, atol=1e-7, rtol=0)
    assert not torch.allclose(observed, reverse, atol=1e-7, rtol=0)


@pytest.mark.parametrize(
    ("early_stop_loss", "expected_steps"),
    [(None, 19), (100.0, 0)],
)
def test_target_value_optimizer_checks_stopping_before_adam_step(
    monkeypatch: pytest.MonkeyPatch,
    early_stop_loss: float | None,
    expected_steps: int,
) -> None:
    runtime = _toy_runtime()
    calls = 0
    original_step = torch.optim.Adam.step

    def counted_step(optimizer, closure=None):
        nonlocal calls
        calls += 1
        return original_step(optimizer, closure)

    monkeypatch.setattr(torch.optim.Adam, "step", counted_step)
    _optimize_delta(
        runtime,
        {"subject": "A", "target": " B"},
        ["A is"],
        coordinate=ModelCoordinate(ModelComponent.MLP_OUTPUT, 0),
        initial=torch.ones(16),
        params={
            "optimization_steps": 20,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "kl_factor": 0.0,
            "clamp_norm_factor": 4.0,
            "early_stop_loss": early_stop_loss,
            "preservation_template": "{subject}",
        },
    )

    assert calls == expected_steps
