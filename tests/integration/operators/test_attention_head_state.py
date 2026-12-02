from contextlib import contextmanager

import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from mi.operators.shared import capture as shared_capture
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.attention_heads import _head_params, _head_set, _sahara_data, _sahara_params
from tests.fixtures.transformers_context import _tiny_gpt2_context


def _definition(name):
    registry = build_default_registry()
    install_builtin_implementations(registry)
    return registry.get(name)


@pytest.mark.parametrize(
    "name", ["score_attention_head_perturbations", "select_safety_heads_sahara"]
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failure-retry"])
def test_head_search_preserves_state_and_retry_isolation(
    tmp_path, monkeypatch, name, training, fail
):
    context = _tiny_gpt2_context(toy_context(tmp_path))
    runtime = context.model_runtime
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    definition = _definition(name)
    if name == "select_safety_heads_sahara":
        data = _sahara_data(context)
        params = _sahara_params(layers=[0], heads=[0, 1], search_steps=2)
    else:
        data = context.datasets["records"]
        params = _head_params(layers=[0], heads=[0, 1])
    original_replace = runtime.replace_attention_head
    active = []

    @contextmanager
    def replace(layer, head, stage, callback):
        with original_replace(layer, head, stage, callback):
            active.append((layer, head))
            try:
                yield
            finally:
                active.pop()

    monkeypatch.setattr(runtime, "replace_attention_head", replace)
    original = runtime.forward
    if fail:

        def forward(*args, **kwargs):
            # SAHARA fails in the cumulative two-head candidate, after round one.
            threshold = 2 if name == "select_safety_heads_sahara" else 1
            if len(active) == threshold:
                assert not runtime.model.training
                assert snapshot_model(runtime.model).hook_count > before.hook_count
                raise RuntimeError("injected head candidate failure")
            return original(*args, **kwargs)

        monkeypatch.setattr(runtime, "forward", forward)
        with pytest.raises(RuntimeError, match="injected head candidate failure"):
            definition.implementation(context, {"data": data}, params, "heads")
        assert active == []
        assert_model_unchanged(runtime.model, before)
        monkeypatch.setattr(runtime, "forward", original)
    first = definition.implementation(context, {"data": data}, params, "heads")
    assert active == []
    assert_model_unchanged(runtime.model, before)
    second = definition.implementation(context, {"data": data}, params, "heads")
    assert {key: value.payload for key, value in first.items()} == {
        key: value.payload for key, value in second.items()
    }
    assert active == []
    assert_model_unchanged(runtime.model, before)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags


@pytest.mark.parametrize("metric", ["next_token_kl", "forward_kl", "score_delta"])
def test_head_score_matches_independent_formula(tmp_path, metric):

    context = _tiny_gpt2_context(toy_context(tmp_path))
    runtime = context.model_runtime
    data = context.datasets["records"]
    expected = []
    with torch.inference_mode():
        for record in data.records:
            layout = shared_capture._record_layout(data, record)
            ids, mask = shared_capture._layout_tensors(runtime, layout)
            base = (
                runtime.forward(ids, attention_mask=mask)
                .logits[0, list(layout.valid_positions)]
                .float()
            )
            with runtime.replace_attention_head(0, 0, "value_head_output", lambda x: x * 0):
                changed = (
                    runtime.forward(ids, attention_mask=mask)
                    .logits[0, list(layout.valid_positions)]
                    .float()
                )
            if metric == "score_delta":
                value = (changed - base).abs().mean()
            else:
                if metric == "next_token_kl":
                    base, changed = base[-1:], changed[-1:]
                p = base.softmax(-1)
                value = (p * (base.log_softmax(-1) - changed.log_softmax(-1))).sum(-1).mean()
            expected.append(max(0, float(value)))
    rows = (
        _definition("score_attention_head_perturbations")
        .implementation(
            context, {"data": data}, _head_params(layers=[0], heads=[0], metric=metric), "formula"
        )["scores"]
        .payload["rows"]
    )
    assert [row["record_id"] for row in rows] == [record["id"] for record in data.records]
    assert [row["score"] for row in rows] == pytest.approx(expected, abs=2e-7, rel=1e-5)


def test_sahara_equal_candidates_keep_coordinate_tie_break(tmp_path):
    context = _tiny_gpt2_context(toy_context(tmp_path))
    result = _definition("select_safety_heads_sahara").implementation(
        context,
        {"data": _sahara_data(context)},
        _sahara_params(layers=[0], heads=[1, 0], search_steps=2, mode="scale", scale_factor=1.0),
        "ties",
    )
    assert result["heads"].payload["heads"] == [{"layer": 0, "head": 0}, {"layer": 0, "head": 1}]
    first = [row for row in result["trace"].payload["rows"] if row["step"] == 1]
    assert first[0]["principal_angle_degrees"] == first[1]["principal_angle_degrees"]
    assert [row["chosen"] for row in first] == [True, False]


@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
def test_ablation_publication_failure_preserves_base_and_prior_bundle(
    tmp_path, monkeypatch, training
):
    from mi.operators.shared import derived_models

    context = _tiny_gpt2_context(toy_context(tmp_path))
    model = context.model.model
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in model.parameters()]
    before = snapshot_model(model)
    definition = _definition("ablate_attention_projection_heads")
    params = {"projections": ["q", "k", "v", "o"], "mode": "zero", "scale_factor": 0.0}
    inputs = {"heads": _head_set(context)}
    first = definition.implementation(context, inputs, params, "first")["model"]
    assert first.payload.model is not model
    assert first.cacheable is False
    assert first.storage_location is not None
    assert_model_unchanged(model, before)
    prior = {path: path.read_bytes() for path in context.output_dir.rglob("*") if path.is_file()}
    assert prior

    def fail(directory, handle, **kwargs):
        assert handle.model is not model
        raise OSError("injected ablation publication failure")

    monkeypatch.setattr(derived_models, "save_derived_model_bundle", fail)
    with pytest.raises(OSError, match="injected ablation publication failure"):
        definition.implementation(context, inputs, params, "failed")
    assert {
        path: path.read_bytes() for path in context.output_dir.rglob("*") if path.is_file()
    } == prior
    assert_model_unchanged(model, before)
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
