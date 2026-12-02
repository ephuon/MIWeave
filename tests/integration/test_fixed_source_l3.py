from pathlib import Path

import pytest
import torch

from mi.operators.evaluation.cooccurrence import operator as cooccurrence
from mi.operators.evaluation.h_neurons import operator as h_neurons
from mi.runtime.assets import AssetResource
from tests.expansion_helpers import dataset, toy_context
from tests.fixtures.transformers_context import _tiny_gpt2_context, _tiny_llama_context
from tests.unit.test_cooccurrence_operator import (
    _everygrams,
    _inputs,
    _params,
    _patch_toy_tokenizer,
)


def h_neurons_case(tmp_path: Path, device: str = "cpu"):
    ctx = _tiny_llama_context(toy_context(tmp_path, device=device), device=device)
    records = [
        {
            "id": f"{split}-{kind}",
            "input": "abc",
            "input_ids": [4, 5 + index, 8],
            "question_id": f"q-{split}-{index}",
            "answer_span": [1, 2],
            "split": split,
            "probe_class": kind,
        }
        for split in ("train", "test")
        for index, kind in enumerate(("faithful", "hallucinated"))
    ]
    params = {
        "model_source": ctx.model.identity.source,
        "model_revision": ctx.model.identity.revision,
        "expected_record_count": 4,
        "layers": [0],
        "epsilon": 1e-8,
        "regularization_c": 1.0,
        "max_iterations": 1000,
        "random_state": 42,
    }
    protocol = {
        "schema_version": "h-neurons-genuine-reduced-protocol/v1",
        "model": {"source": params["model_source"], "revision": params["model_revision"]},
        "layers": [0],
    }
    inputs = {
        "data": dataset(ctx, records),
        "protocol": AssetResource(
            "protocol", "manifest", Path("protocol.json"), None, None, protocol, "p", "p"
        ),
    }
    return ctx, inputs, params


def run_h_neurons_case(tmp_path: Path, device: str = "cpu"):
    ctx, inputs, params = h_neurons_case(tmp_path, device)
    model = ctx.model_runtime.model
    model.train()
    weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    report = h_neurons.measure_identification(ctx, inputs, params, "identify")["report"]
    assert len(report.payload["features"]) == 4
    assert len(report.payload["training_rows"]) == 4
    assert len(report.payload["predictions"]) == 2
    assert report.producer_operator == "h_neurons.measure_identification"
    assert model.training
    assert all(not module._forward_hooks for module in model.modules())
    assert all(
        torch.equal(value.detach().cpu(), weights[name])
        for name, value in model.state_dict().items()
    )
    return report


def run_cooccurrence_case(tmp_path: Path, monkeypatch, device: str = "cpu"):
    ctx = _tiny_gpt2_context(toy_context(tmp_path, device=device), device=device)
    _patch_toy_tokenizer(ctx, monkeypatch)
    monkeypatch.setattr(cooccurrence, "_normalizer", lambda: (str.split, _everygrams))
    monkeypatch.setattr(cooccurrence, "_stopword_ids", lambda tokenizer: set())
    model = ctx.model_runtime.model
    model.train()
    inputs, params = _inputs(ctx), _params(ctx)
    params["max_length"] = 32
    inputs["protocol"].payload["tokenizer"] = {
        "source": params["model_source"],
        "revision": params["tokenizer_revision"],
    }
    report = cooccurrence.measure_factual_cooccurrence(ctx, inputs, params, "count")["report"]
    assert report.payload["document_count"] == 2
    assert report.producer_operator == "cooccurrence.measure_factual_cooccurrence"
    assert model.training
    assert all(not module._forward_hooks for module in model.modules())
    return report


def test_h_neurons_identification_executes_and_cleans_up(tmp_path):
    run_h_neurons_case(tmp_path)


def test_cooccurrence_executes_transformers_and_restores_mode(tmp_path, monkeypatch):
    run_cooccurrence_case(tmp_path, monkeypatch)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda ctx, inputs, params: params.update(model_revision="wrong"), "identity mismatch"),
        (lambda ctx, inputs, params: params.update(expected_record_count=5), "count or identity"),
        (
            lambda ctx, inputs, params: inputs["data"].records[0].update(answer_span=[3, 4]),
            "invalid H-Neurons",
        ),
    ],
)
def test_h_neurons_rejects_invalid_protocol_and_preserves_hooks(tmp_path, mutation, match):
    ctx, inputs, params = h_neurons_case(tmp_path)
    ctx.model_runtime.model.train()
    mutation(ctx, inputs, params)
    with pytest.raises(ValueError, match=match):
        h_neurons.measure_identification(ctx, inputs, params, "identify")
    assert ctx.model_runtime.model.training
    assert all(not module._forward_hooks for module in ctx.model_runtime.model.modules())


def test_h_neurons_forward_failure_restores_hooks(tmp_path, monkeypatch):
    ctx, inputs, params = h_neurons_case(tmp_path)
    model = ctx.model_runtime.model
    model.train()

    def fail(*args, **kwargs):
        raise RuntimeError("injected forward failure")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        h_neurons.measure_identification(ctx, inputs, params, "identify")
    assert model.training
    assert all(not module._forward_hooks for module in model.modules())


def test_cooccurrence_forward_failure_restores_model_mode(tmp_path, monkeypatch):
    ctx = _tiny_gpt2_context(toy_context(tmp_path))
    _patch_toy_tokenizer(ctx, monkeypatch)
    monkeypatch.setattr(cooccurrence, "_normalizer", lambda: (str.split, _everygrams))
    monkeypatch.setattr(cooccurrence, "_stopword_ids", lambda tokenizer: set())
    inputs, params = _inputs(ctx), _params(ctx)
    params["max_length"] = 32
    inputs["protocol"].payload["tokenizer"] = {
        "source": params["model_source"],
        "revision": params["tokenizer_revision"],
    }
    model = ctx.model_runtime.model
    model.train()

    def fail(*args, **kwargs):
        raise RuntimeError("injected forward failure")

    monkeypatch.setattr(model, "forward", fail)
    with pytest.raises(RuntimeError, match="injected"):
        cooccurrence.measure_factual_cooccurrence(ctx, inputs, params, "count")
    assert model.training
    assert all(not module._forward_hooks for module in model.modules())
