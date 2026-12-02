import pytest
import torch

from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.operators.editing.memit.operator import (
    _capture_memit_representations,
    _memit_repository_solve,
    _optimize_memit_target,
)
from mi.operators.shared.capture import _capture, _subject_position
from tests.fixtures.editing import _toy_runtime


def test_memit_repository_solve_uses_unregularized_cpu_float64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    moment = torch.eye(2, dtype=torch.float32)
    keys = torch.eye(2, dtype=torch.float32)
    target_error = torch.tensor([[3.0, 6.0], [-3.0, 0.0]], dtype=torch.float32)
    original_solve = torch.linalg.solve
    solve_calls = 0

    def recorded_solve(system: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        nonlocal solve_calls
        solve_calls += 1
        assert system.device.type == right.device.type == "cpu"
        assert system.dtype == right.dtype == torch.float64
        return original_solve(system, right)

    def forbidden_eye(*_args, **_kwargs):
        raise AssertionError("fixed-repository MEMIT must not add a ridge")

    monkeypatch.setattr(torch.linalg, "solve", recorded_solve)
    monkeypatch.setattr(torch, "eye", forbidden_eye)
    solved, residual, update = _memit_repository_solve(
        moment,
        keys,
        target_error,
        moment_weight=2.0,
        remaining_layers=3,
    )

    assert solve_calls == 1
    assert solved.device.type == residual.device.type == update.device.type == "cpu"
    assert solved.dtype == residual.dtype == torch.float64
    assert update.dtype == torch.float32
    assert torch.equal(solved, torch.tensor([[1 / 3, 0.0], [0.0, 1 / 3]], dtype=torch.float64))
    assert torch.equal(residual, target_error.to(torch.float64) / 3)
    assert torch.equal(update, torch.tensor([[1 / 3, 2 / 3], [-1 / 3, 0]]))


def test_memit_repository_solve_rejects_empty_layer_remainder() -> None:
    with pytest.raises(ValueError, match="remaining layer count"):
        _memit_repository_solve(
            torch.eye(1),
            torch.eye(1),
            torch.ones(1, 1),
            moment_weight=1.0,
            remaining_layers=0,
        )


def test_memit_target_optimizer_uses_one_right_padded_repository_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _toy_runtime()
    forward_calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    use_cache_calls: list[bool] = []
    adam_kwargs: dict[str, object] = {}
    original_forward = runtime.forward
    original_adam = torch.optim.Adam

    def recorded_forward(input_ids: torch.Tensor, **kwargs):
        attention_mask = kwargs.get("attention_mask")
        use_cache_calls.append(bool(kwargs.get("use_cache")))
        forward_calls.append(
            (
                input_ids.detach().clone(),
                attention_mask.detach().clone()
                if isinstance(attention_mask, torch.Tensor)
                else None,
            )
        )
        return original_forward(input_ids, **kwargs)

    def recorded_adam(parameters, *args, **kwargs):
        adam_kwargs.update(kwargs)
        return original_adam(parameters, *args, **kwargs)

    monkeypatch.setattr(runtime, "forward", recorded_forward)
    monkeypatch.setattr(torch.optim, "Adam", recorded_adam)
    target = _optimize_memit_target(
        runtime,
        {"subject": "A", "target": " B"},
        ["A is", "A appears in a longer context"],
        coordinate=ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0),
        params={
            "optimization_steps": 20,
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "kl_factor": 0.0,
            "clamp_norm_factor": 4.0,
            "early_stop_loss": 100.0,
            "preservation_template": "{subject}",
        },
    )

    assert target.shape == (16,)
    assert len(forward_calls) == 1
    input_ids, attention_mask = forward_calls[0]
    assert input_ids.shape[0] == 3
    assert use_cache_calls == [True]
    assert attention_mask is not None
    assert attention_mask.shape == input_ids.shape
    target_ids = runtime.tokenizer.encode(" B", add_special_tokens=True)
    target_prefix = runtime.tokenizer.decode(target_ids[:-1])
    expected_prompts = [
        f"A is{target_prefix}",
        f"A appears in a longer context{target_prefix}",
        "A",
    ]
    expected_rows = [
        runtime.tokenizer.encode(text, add_special_tokens=True) for text in expected_prompts
    ]
    expected_lengths = torch.tensor([len(row) for row in expected_rows])
    assert torch.equal(attention_mask.sum(dim=1), expected_lengths)
    for row, values in enumerate(expected_rows):
        assert torch.equal(input_ids[row, : len(values)], torch.tensor(values))
    assert "foreach" not in adam_kwargs
    assert "fused" not in adam_kwargs


def test_memit_representation_capture_uses_one_right_padded_repository_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _toy_runtime()
    contexts = ["A is", "A appears in a longer context", "C"]
    subjects = ["A", "A", "C"]
    coordinate = ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, 0)
    forward_calls: list[tuple[torch.Tensor, torch.Tensor | None, bool]] = []
    captured_batches: list[torch.Tensor] = []
    original_forward = runtime.forward

    def recorded_forward(input_ids: torch.Tensor, **kwargs):
        attention_mask = kwargs.get("attention_mask")
        forward_calls.append(
            (
                input_ids.detach().clone(),
                attention_mask.detach().clone()
                if isinstance(attention_mask, torch.Tensor)
                else None,
                bool(kwargs.get("use_cache")),
            )
        )
        with runtime.capture(coordinate) as captured:
            result = original_forward(input_ids, **kwargs)
        assert len(captured) == 1
        captured_batches.append(captured[0].detach().clone())
        return result

    monkeypatch.setattr(runtime, "forward", recorded_forward)
    observed = _capture_memit_representations(
        runtime,
        contexts,
        subjects,
        coordinate,
    )

    assert observed.ndim == 2
    assert observed.shape[0] == len(contexts)
    assert len(forward_calls) == 1
    input_ids, attention_mask, use_cache = forward_calls[0]
    assert input_ids.shape[0] == len(contexts)
    assert attention_mask is not None
    assert use_cache is True
    encoded = [runtime.tokenizer.encode(text) for text in contexts]
    assert torch.equal(attention_mask.sum(dim=1), torch.tensor([len(values) for values in encoded]))
    for row, values in enumerate(encoded):
        assert torch.equal(input_ids[row, : len(values)], torch.tensor(values))

    # Selection from the actual batched forward must remain bitwise exact.
    assert len(captured_batches) == 1
    expected_batch = torch.stack(
        [
            captured_batches[0][row, _subject_position(runtime, text, subject)]
            for row, (text, subject) in enumerate(zip(contexts, subjects, strict=True))
        ]
    )
    assert torch.equal(observed, expected_batch)

    monkeypatch.setattr(runtime, "forward", original_forward)
    expected = torch.stack(
        [
            _capture(runtime, values, coordinate)[0, _subject_position(runtime, text, subject)]
            for text, subject, values in zip(contexts, subjects, encoded, strict=True)
        ]
    )
    # Changing GEMM batch shapes can change FP32 rounding, notably on x86/MKL.
    torch.testing.assert_close(observed, expected, rtol=1e-6, atol=1e-7)


def test_memit_representation_capture_uses_repository_chunk_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _toy_runtime()
    batch_sizes: list[int] = []
    original_forward = runtime.forward

    def recorded_forward(input_ids: torch.Tensor, **kwargs):
        batch_sizes.append(input_ids.shape[0])
        return original_forward(input_ids, **kwargs)

    monkeypatch.setattr(runtime, "forward", recorded_forward)
    contexts = [f"A context {index}" for index in range(129)]
    observed = _capture_memit_representations(
        runtime,
        contexts,
        ["A"] * len(contexts),
        ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, 0),
    )

    assert observed.shape[0] == len(contexts)
    assert batch_sizes == [128, 1]


def test_memit_repository_batches_reject_invalid_layouts() -> None:
    runtime = _toy_runtime()
    coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)

    with pytest.raises(ValueError, match="contexts and subjects must align"):
        _capture_memit_representations(runtime, ["A"], [], coordinate)

    runtime.tokenizer.padding_side = "left"
    with pytest.raises(ValueError, match="requires right padding"):
        _capture_memit_representations(runtime, ["A"], ["A"], coordinate)
    with pytest.raises(ValueError, match="requires right padding"):
        _optimize_memit_target(
            runtime,
            {"subject": "A", "target": " B"},
            ["A is"],
            coordinate=ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0),
            params={},
        )
