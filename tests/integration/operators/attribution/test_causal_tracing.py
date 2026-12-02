from dataclasses import replace

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, dataset, snapshot_model, toy_context
from tests.fixtures.transformers_context import _tiny_gpt2_context


@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize(
    "stage", ["success", "clean", "embedding", "corruption", "capture", "restore"]
)
def test_registered_causal_tracing_restores_state(tmp_path, monkeypatch, training, stage):
    context = _tiny_gpt2_context(toy_context(tmp_path), layers=2)
    runtime = context.model_runtime
    text = "Alice lives in"
    ids = runtime.tokenizer.encode(text)
    with torch.no_grad():
        target_id = int(runtime.forward(torch.tensor([ids])).logits[0, -1].argmax())
    target = f"<{target_id}>"
    assert runtime.tokenizer.encode(text + target) == ids + [target_id]
    data = dataset(context, [{"id": "fact", "input": text, "subject": "Alice", "target": target}])
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("causal_tracing.run")
    params = definition.params_model.model_validate(
        {
            "replicas": 2,
            "noise": {"mode": "absolute", "value": 0.5},
            "components": ["state", "mlp", "attention"],
            "layers": [0, 1],
            "tokens": "subject_last",
            "window_size": 3,
        }
    ).model_dump()
    original = runtime.forward
    calls = 0
    failure_call = {"clean": 1, "embedding": 2, "corruption": 3, "capture": 4, "restore": 5}

    def forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        assert not runtime.model.training
        if calls == failure_call.get(stage):
            if stage != "clean":
                assert snapshot_model(runtime.model).hook_count > before.hook_count
            raise RuntimeError("injected causal tracing failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", forward)
    if stage == "success":
        first = definition.implementation(context, {"data": data}, params, "trace")["trace"].payload
        second = definition.implementation(context, {"data": data}, params, "trace")[
            "trace"
        ].payload
        assert first == second
        record = first["records"][0]
        assert record["target_token_id"] == target_id
        assert [scan["component"] for scan in record["scans"]] == ["state", "mlp", "attention"]
        for scan in record["scans"]:
            expected_ranges = (
                [{"start": 0, "end": 1}, {"start": 1, "end": 2}]
                if scan["component"] == "state"
                else [{"start": 0, "end": 2}] * 2
            )
            assert scan["restored_layer_ranges"] == expected_ranges
            restored = torch.tensor(scan["restored_probability"], dtype=torch.float64)
            effects = torch.tensor(scan["indirect_effect"], dtype=torch.float64)
            assert restored.shape == (1, 2)
            assert torch.isfinite(restored).all()
            assert torch.equal(effects, restored - record["corrupted_probability"])
    else:
        with pytest.raises(RuntimeError, match="injected causal tracing failure"):
            definition.implementation(context, {"data": data}, params, "trace")
        assert calls == failure_call[stage]
    expected = replace(before, gradients={key: None for key in before.gradients})
    assert_model_unchanged(runtime.model, expected)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
