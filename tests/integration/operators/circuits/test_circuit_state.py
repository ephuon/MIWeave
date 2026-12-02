from dataclasses import replace

import pytest
import torch

from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.handle import ModelHandle
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from mi.runtime.model_runtime import ModelRuntime
from tests.expansion_helpers import (
    assert_model_unchanged,
    paired_dataset,
    snapshot_model,
    toy_context,
)
from tests.fixtures.circuits import _eap_data, _eap_params, _eap_scorer


def _context(tmp_path):
    tl = pytest.importorskip("transformer_lens")
    context = toy_context(tmp_path)
    model = tl.HookedTransformer(
        tl.HookedTransformerConfig(
            n_layers=1,
            d_model=8,
            n_ctx=16,
            d_head=8,
            n_heads=1,
            d_mlp=16,
            d_vocab=64,
            act_fn="relu",
            normalization_type=None,
            device="cpu",
        )
    ).eval()
    handle = ModelHandle.from_model(
        model, source="tiny-tl", revision="fixture", backend="transformer_lens"
    )
    context.model = handle
    context.model_runtime = ModelRuntime(
        handle, context.tokenizer, TransformerLensAdapter(model), torch.device("cpu"), torch.float32
    )
    return context


@pytest.mark.parametrize("name", ["acdc.discover_circuit", "eap.discover_circuit"])
@pytest.mark.parametrize("training", [False, True], ids=["eval", "train"])
@pytest.mark.parametrize("stage", ["success", "capture", "patch"])
def test_circuit_state_flags_hooks_gradients_and_retry(
    tmp_path, monkeypatch, name, training, stage
):
    context = _context(tmp_path)
    runtime = context.model_runtime
    model = runtime.model
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get(name)
    acdc = name.startswith("acdc")
    inputs = {"data": _eap_data(context)}
    if acdc:
        for record in inputs["data"].records:
            record["input"] = {"clean": record["clean"], "corrupted": record["corrupted"]}
        params = definition.params_model.model_validate(
            {"clean_member": "clean", "corrupted_member": "corrupted", "threshold": 0.001}
        ).model_dump()
    else:
        inputs["scorer"] = _eap_scorer(context)
        params = definition.params_model.model_validate(
            _eap_params(
                graph={
                    "attention_inputs": "split_qkv",
                    "position_embeddings": "omit",
                    "features": "component",
                    "positions": "shared",
                }
            )
        ).model_dump()
    model.train(training)
    for index, parameter in enumerate(model.parameters()):
        parameter.requires_grad_(index % 2 == 0)
        parameter.grad = torch.ones_like(parameter)
    flags = (model.cfg.use_attn_result, model.cfg.use_split_qkv_input, model.cfg.use_hook_mlp_in)
    requires_grad = [p.requires_grad for p in model.parameters()]
    before = snapshot_model(model)
    # Paper scope clears gradients; the EAP common scope preserves existing gradients.
    expected = replace(before, gradients={n: None for n in before.gradients}) if acdc else before
    with monkeypatch.context() as patch:
        if stage != "success":
            target = model if acdc else runtime
            method = (
                ("run_with_cache" if stage == "capture" else "run_with_hooks")
                if acdc
                else "forward"
            )
            original = getattr(target, method)
            calls = 0

            def fail(*args, **kwargs):
                nonlocal calls
                calls += 1
                result = original(*args, **kwargs)
                # ACDC graph probing occurs before model scope; fail in actual capture.
                stop = 2 if acdc and stage == "capture" else 1 if stage == "capture" else 2
                if calls == stop:
                    raise RuntimeError("injected circuit failure")
                return result

            patch.setattr(target, method, fail)
            with pytest.raises(RuntimeError, match="injected circuit failure"):
                definition.implementation(context, inputs, params, "circuit")
        else:
            result = definition.implementation(context, inputs, params, "circuit")
            assert (
                len(result["circuit"].payload["graph_fingerprint" if acdc else "fingerprint"]) == 64
            )
    assert_model_unchanged(model, expected)
    assert (
        model.cfg.use_attn_result,
        model.cfg.use_split_qkv_input,
        model.cfg.use_hook_mlp_in,
    ) == flags
    assert [p.requires_grad for p in model.parameters()] == requires_grad
    result = definition.implementation(context, inputs, params, "retry")
    assert len(result["circuit"].payload["graph_fingerprint" if acdc else "fingerprint"]) == 64
    assert_model_unchanged(model, expected)
    assert [p.requires_grad for p in model.parameters()] == requires_grad
    assert (
        model.cfg.use_attn_result,
        model.cfg.use_split_qkv_input,
        model.cfg.use_hook_mlp_in,
    ) == flags


def test_acdc_toy_fallback_uses_dedicated_implementation_without_builtin_recursion(
    tmp_path, monkeypatch
):
    from mi.operators import builtin
    from mi.operators.circuits.acdc import operator, toy

    context = toy_context(tmp_path)
    data = paired_dataset(
        context, [{"id": "a", "clean": "abc", "corrupted": "xyz"}], members=("clean", "corrupted")
    )
    inputs = {"data": data}
    for record in data.records:
        record["input"] = {"clean": record["clean"], "corrupted": record["corrupted"]}
    params = {"clean_member": "clean", "corrupted_member": "corrupted", "threshold": 0.001}
    expected = toy.acdc_discover_circuit(context, inputs, params, "toy")
    before = snapshot_model(context.model.model)
    # The registered entry must not resolve the historical builtin toy alias anymore.
    monkeypatch.setattr(builtin, "acdc_discover_circuit", operator.acdc_discover_circuit)
    actual = operator.acdc_discover_circuit(context, inputs, params, "toy")
    assert {k: v.to_dict() for k, v in actual.items()} == {
        k: v.to_dict() for k, v in expected.items()
    }
    assert_model_unchanged(context.model.model, before)
