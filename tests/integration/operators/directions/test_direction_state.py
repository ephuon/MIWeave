import pytest
import torch

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    paired_dataset,
    snapshot_model,
    toy_context,
)
from tests.fixtures.directions import _class_data, _paired
from tests.fixtures.transformers_context import _tiny_gpt2_context

NAMES = [
    "build_direction",
    "build_contrastive_mean_direction",
    "fit_contrastive_pca_direction",
    "fit_persona_directions",
    "fit_contrastive_centroid_directions",
    "score_direction_projection",
    "score_centroid_contrast",
]


def _case(context, name):
    if name == "build_direction":
        data = paired_dataset(
            context,
            [
                {
                    "id": "a",
                    "positive": "abc",
                    "negative": "abd",
                    "input": {"positive": "abc", "negative": "abd"},
                }
            ],
            members=("positive", "negative"),
        )
        return {"data": data}, {
            "positive_member": "positive",
            "negative_member": "negative",
            "component": "layer.input",
            "layer": 0,
            "alignment": "strict",
        }
    if name in {"build_contrastive_mean_direction", "fit_contrastive_pca_direction"}:
        raw = {
            "positive_member": "positive",
            "negative_member": "negative",
            "component": "layer.output",
            "layer": 0,
            "tokens": "last",
        }
        if name == "fit_contrastive_pca_direction":
            raw["method"] = "pca_pairwise"
        return {"data": _paired(context)}, raw
    if name == "fit_persona_directions":
        return {"data": _paired(context)}, {
            "positive_member": "positive",
            "negative_member": "negative",
            "positive_response_span_field": "positive_response",
            "negative_response_span_field": "negative_response",
            "component": "layer.output",
            "layers": [0],
        }
    inputs = {"data": _class_data(context)}
    if name == "fit_contrastive_centroid_directions":
        return inputs, {
            "class_field": "class",
            "positive_value": "positive",
            "negative_value": "negative",
            "component": "layer.output",
            "layers": [0],
            "span_field": "response",
            "token_selector": "last",
            "direction": "positive_minus_negative",
        }
    if name == "score_direction_projection":
        inputs["direction"] = artifact("ResidualDirection", {"values": [1.0] * 16})
        return inputs, {
            "component": "layer.output",
            "layer": 0,
            "span_field": "response",
            "token_reduction": "mean_span",
            "projection": "cosine",
        }
    inputs["centroids"] = artifact(
        "ContrastiveCentroidDirectionSet",
        {
            "model_fingerprint": context.model.fingerprint,
            "directions": [
                {
                    "layer": 0,
                    "positive_centroid": [1.0] + [0.0] * 15,
                    "negative_centroid": [0.0, 1.0] + [0.0] * 14,
                }
            ],
        },
    )
    return inputs, {
        "layer": 0,
        "component": "layer.output",
        "span_field": "response",
        "token_selector": "last",
        "threshold": 0.0,
        "positive_label": "P",
        "negative_label": "N",
    }


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("failure", [False, True], ids=["success", "forward-error"])
def test_registered_direction_operator_restores_model(
    tmp_path, monkeypatch, name, training, failure
):
    context = _tiny_gpt2_context(toy_context(tmp_path))
    runtime = context.model_runtime
    runtime.model.train(training)
    for index, parameter in enumerate(runtime.model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in runtime.model.parameters()]
    before = snapshot_model(runtime.model)
    inputs, raw = _case(context, name)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    params = definition.params_model.model_validate(raw).model_dump(exclude_none=True)
    if failure:

        def fail(*args, **kwargs):
            assert not runtime.model.training
            raise RuntimeError("injected direction forward failure")

        monkeypatch.setattr(runtime, "forward", fail)
        with pytest.raises(RuntimeError, match="injected direction forward failure"):
            definition.implementation(context, inputs, params, name)
    else:
        outputs = definition.implementation(context, inputs, params, name)
        assert set(outputs) == set(definition.outputs)
        assert all(value.payload for value in outputs.values())
    assert_model_unchanged(runtime.model, before)
    assert [parameter.requires_grad for parameter in runtime.model.parameters()] == flags
