import pytest
import torch

from mi.operators import params
from mi.operators.attribution.attribute_units import operator as attribution_operator
from mi.operators.directions.select_contrastive_direction import operator as selection_operator
from mi.operators.editing.apply_weight_updates import operator as editing_operator
from mi.operators.observation.capture_activations import operator as capture_operator
from mi.operators.observation.compute_activation_frequency.params import ActivationConditionParams
from mi.operators.shared import capture, runtime
from mi.operators.shared.params import TokenSelectorParams
from tests.expansion_helpers import toy_context


def test_shared_capture_and_nested_params_keep_single_compatibility_definitions() -> None:
    for name in ("_coordinate", "_record_layout", "_layout_tensors", "_capture_many"):
        assert getattr(capture_operator, name) is getattr(capture, name)
    assert editing_operator._model is runtime._model
    for name in ("_runtime", "_eval_mode"):
        assert getattr(capture_operator, name) is getattr(runtime, name)
    assert selection_operator._capture_vectors is capture._capture_vectors
    assert selection_operator._layers is capture._layers
    assert attribution_operator._model_scope is runtime._model_scope
    assert attribution_operator._runtime is runtime._paper_runtime
    assert params.TokenSelectorParams is TokenSelectorParams
    assert params.ActivationConditionParams is ActivationConditionParams
    attribution = params.AttributeUnitsParams(
        method="activation", token_selector={"mode": "span", "field": "subject"}
    )
    assert type(attribution.token_selector) is TokenSelectorParams


@pytest.mark.parametrize("failure", [False, True])
def test_paper_gradient_scope_restores_flags_and_clears_gradients(tmp_path, failure) -> None:
    model_runtime = toy_context(tmp_path).model_runtime
    model = model_runtime.model
    model.train()
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = [parameter.requires_grad for parameter in model.parameters()]

    def invoke():
        with runtime._model_scope(model_runtime, gradients=True):
            assert not model.training
            assert not any(parameter.requires_grad for parameter in model.parameters())
            if failure:
                raise RuntimeError("scope failure")

    if failure:
        with pytest.raises(RuntimeError, match="scope failure"):
            invoke()
    else:
        invoke()
    assert model.training
    assert [parameter.requires_grad for parameter in model.parameters()] == flags
    assert all(parameter.grad is None for parameter in model.parameters())
