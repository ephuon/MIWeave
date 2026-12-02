import importlib
from dataclasses import replace

import pytest
import torch

from mi.core.tensor_sidecars import load_tensor_sidecar
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from mi.operators.shared.generation import _sample_contrast
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    dataset,
    snapshot_model,
    toy_context,
)
from tests.fixtures.transformers_context import _tiny_gpt2_context


def _context(tmp_path):
    return _tiny_gpt2_context(
        toy_context(
            tmp_path,
            [
                {"id": "a", "input": "abc", "label": "positive"},
                {"id": "b", "input": "xyz", "label": "positive"},
            ],
        ),
        layers=2,
    )


def _case(context, variant):
    registry = build_default_registry()
    install_builtin_implementations(registry)
    inputs = {"data": context.datasets["records"]}
    if variant.startswith("dola"):
        name = "dola.decode"
        raw = {
            "task": "generate",
            "selection": "dynamic",
            "premature_layers": [0, 1],
            "relative_top": 0.0,
            "generation": {"max_new_tokens": 3},
        }
    elif variant.startswith("style"):
        name = "style_neurons.steer_decode"
        reference = variant == "style-reference"
        inputs["selection"] = artifact(
            "NeuronSelection",
            {
                "model_fingerprint": context.model.fingerprint,
                "component": "mlp.nonlinearity_output",
                "group_dimension": "label",
                "source_group": "positive",
                "layers": {"0": [0, 1]},
                "selection_fingerprint": "explicit-test-selection",
            },
        )
        raw = {
            "contrast": {
                "mode": "reference_model" if reference else "style_layers",
                "relative_top": 0.0,
                **({} if reference else {"candidate_layers": [0, 1]}),
            },
            "generation": {"max_new_tokens": 3, "stop_on_eos": False},
        }
    else:
        name = "activation_sharpness_decode"
        raw = {
            "task": "generate",
            "info_layer": 0,
            "alpha": 0.5,
            "base_method": "dola_dynamic",
            "premature_layers": [0, 1],
            "generation": {"max_new_tokens": 3},
        }
    definition = registry.get(name)
    return (
        definition,
        inputs,
        definition.params_model.model_validate(raw).model_dump(exclude_none=True),
    )


@pytest.mark.parametrize(
    "variant", ["dola-dynamic", "style-layers", "style-reference", "sharp-dola"]
)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "prefill", "decode"])
def test_contrastive_decode_cache_cleanup_and_retry(
    tmp_path, monkeypatch, variant, training, stage
):
    context = _context(tmp_path)
    runtime = context.model_runtime
    definition, inputs, params = _case(context, variant)
    module = importlib.import_module(definition.implementation.__module__)
    if not variant.startswith("sharp"):
        monkeypatch.setattr(module, "_sample_contrast", lambda *args, **kwargs: 2)
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [p.requires_grad for p in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    expected = (
        before
        if variant.startswith("sharp")
        else replace(before, gradients={name: None for name in before.gradients})
    )
    original = runtime.forward
    calls = []
    failure = stage != "success"

    def forward(input_ids, **kwargs):
        if kwargs.get("use_cache"):
            calls.append(
                (
                    input_ids.shape[-1],
                    kwargs["attention_mask"].shape[-1],
                    kwargs.get("past_key_values") is not None,
                )
            )
            if failure and len(calls) == (1 if stage == "prefill" else 2):
                assert not runtime.model.training
                if not variant.startswith("sharp"):
                    assert snapshot_model(runtime.model).hook_count > before.hook_count
                raise RuntimeError("injected contrastive forward failure")
        output = original(input_ids, **kwargs)
        if variant.startswith("sharp") and kwargs.get("use_cache"):
            # Keep this lifecycle test on the length-stop path through two cache decodes.
            output.logits[..., runtime.tokenizer.eos_token_id] = -1e6
        return output

    monkeypatch.setattr(runtime, "forward", forward)
    if failure:
        with pytest.raises(RuntimeError, match="injected contrastive forward failure"):
            definition.implementation(context, inputs, params, "decode")
        assert_model_unchanged(runtime.model, expected)
        failure = False
        calls.clear()
    first = definition.implementation(context, inputs, params, "decode")
    assert len(calls) == 6
    for index in [0, 3]:
        prefill, one, two = calls[index : index + 3]
        assert prefill[0] > 1 and prefill[0] == prefill[1] and prefill[2] is False
        assert one == (1, prefill[1] + 1, True)
        assert two == (1, prefill[1] + 2, True)
    assert_model_unchanged(runtime.model, expected)
    second = definition.implementation(context, inputs, params, "decode")
    assert {key: value.payload for key, value in first.items()} == {
        key: value.payload for key, value in second.items()
    }
    assert_model_unchanged(runtime.model, expected)
    assert [p.requires_grad for p in runtime.model.parameters()] == flags


@pytest.mark.parametrize("selection,premature", [("none", []), ("fixed", [0]), ("dynamic", [0, 1])])
@pytest.mark.parametrize("normalization", ["none", "log_softmax"])
def test_dola_candidate_scores_and_diagnostics_remain_aligned(
    tmp_path, selection, premature, normalization
):
    context = _context(tmp_path)
    definition, _, _ = _case(context, "dola-dynamic")
    data = dataset(context, [{"id": "a", "input": "abc", "candidates": ["x", "yz"]}])
    params = definition.params_model.model_validate(
        {
            "task": "score_candidates",
            "selection": selection,
            "premature_layers": premature,
            "relative_top": 0.0,
            "divergence": "reverse_jsd",
            "scoring": {"normalization": normalization},
            "emit_diagnostics": True,
        }
    ).model_dump(exclude_none=True)
    output = definition.implementation(context, {"data": data}, params, "score")
    rows = output["results"].payload["rows"]
    trace = output["diagnostics"].payload
    tokens = load_tensor_sidecar(trace["selected_tokens"])
    scores = load_tensor_sidecar(trace["scores"])
    layers = load_tensor_sidecar(trace["selected_layers"])
    assert len(trace["row_index"]) == sum(row["scored_token_count"] for row in rows)
    assert [row["candidate_index"] for row in rows] == [0, 1]
    for row in rows:
        indices = [
            i
            for i, item in enumerate(trace["row_index"])
            if item["candidate_index"] == row["candidate_index"]
        ]
        assert row["sequence_score"] == pytest.approx(
            float(scores[indices, tokens[indices]].sum()), abs=1e-6
        )
        assert set(layers[indices].tolist()) <= ({-1} if selection == "none" else set(premature))


@pytest.mark.parametrize(
    "variant,message",
    [
        ("dola-dynamic", "strictly earlier"),
        ("style-layers", "fingerprint"),
        ("sharp-dola", "valid premature"),
    ],
)
def test_contrastive_invalid_inputs_preserve_model(tmp_path, variant, message):
    context = _context(tmp_path)
    definition, inputs, params = _case(context, variant)
    if variant == "style-layers":
        inputs["selection"].payload["model_fingerprint"] = "wrong"
    else:
        params["premature_layers"] = [context.model_runtime.num_layers]
    before = snapshot_model(context.model.model)
    with pytest.raises(ValueError, match=message):
        definition.implementation(context, inputs, params, "invalid")
    assert_model_unchanged(context.model.model, before)


@pytest.mark.parametrize("decoding", ["greedy", "sample"])
def test_contrast_sampler_penalizes_each_repeated_token_once(decoding):
    scores = torch.tensor([1.0, 2.0, 3.0])
    before = scores.clone()
    result = _sample_contrast(
        scores,
        decoding=decoding,
        temperature=0.8,
        top_k=1,
        top_p=0.95,
        repetition_penalty=2.0,
        previous=[2, 2],
        generator=torch.Generator().manual_seed(7),
    )
    assert result == 1
    assert torch.equal(scores, before)


def test_contrast_sampler_rejects_invalid_distribution():
    with pytest.raises(ValueError, match="invalid distribution"):
        _sample_contrast(
            torch.full((3,), -torch.inf),
            decoding="sample",
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            previous=[],
            generator=torch.Generator(),
        )
