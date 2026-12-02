from __future__ import annotations

import pytest
import torch

from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.handle import ModelHandle
from mi.operators.expansion import (
    eap_discover_circuit,
)
from mi.runtime.model_runtime import ModelRuntime
from tests.expansion_helpers import (
    artifact,
    paired_dataset,
)


def _eap_data(context, *, same=False, unequal=False):
    records = [
        {"id": "a", "clean": "abc", "corrupted": "abc" if same else ("xy" if unequal else "xyz")},
        {"id": "b", "clean": "def", "corrupted": "def" if same else "uvw"},
    ]
    return paired_dataset(context, records, members=("clean", "corrupted"))


def _eap_params(**overrides):
    return {
        "clean_member": "clean",
        "corrupted_member": "corrupted",
        "objective": "scorer",
        "metric_tokens": "last",
        "graph": {
            "edges": [
                {
                    "id": "edge-0",
                    "sender": {"component": "layer.input", "layer": 0},
                    "receiver": {"component": "layer.output", "layer": 0},
                }
            ]
        },
        "score_reduction": "mean_absolute",
        "selection": {"mode": "top_k", "k": 1},
        **overrides,
    }


def _eap_scorer(context):
    return artifact(
        "DifferentiableCircuitScorer",
        {
            "kind": "target_logit",
            "target_token_id": 2,
            "model_fingerprint": context.model.fingerprint,
            "tokenizer_fingerprint": context.tokenizer.fingerprint,
        },
    )


def _run_eap_on_tiny_transformer_lens(
    context, *, device="cpu", full_graph=False, injected_failure=False
) -> None:
    transformer_lens = pytest.importorskip("transformer_lens")
    config = transformer_lens.HookedTransformerConfig(
        n_layers=1,
        d_model=16,
        n_ctx=16,
        d_head=8,
        n_heads=2,
        d_mlp=32,
        d_vocab=64,
        act_fn="relu",
        normalization_type=None,
        device=device,
    )
    model = transformer_lens.HookedTransformer(config).eval()
    handle = ModelHandle.from_model(
        model, source="tiny-tl", revision="fixture", backend="transformer_lens"
    )
    context.model = handle
    context.model_runtime = ModelRuntime(
        handle,
        context.tokenizer,
        TransformerLensAdapter(model),
        torch.device(device),
        torch.float32,
    )
    scorer = _eap_scorer(context)
    params = _eap_params()
    if full_graph:
        params["graph"] = {
            "attention_inputs": "split_qkv",
            "position_embeddings": "omit",
            "features": "component",
            "positions": "shared",
        }
        params["selection"] = {"mode": "top_k", "k": 100}
    before_flags = (
        model.cfg.use_attn_result,
        model.cfg.use_split_qkv_input,
        model.cfg.use_hook_mlp_in,
    )
    if injected_failure:
        original = context.model_runtime.forward
        calls = 0

        def fail(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("injected TransformerLens EAP failure")
            return original(*args, **kwargs)

        context.model_runtime.forward = fail
        with pytest.raises(RuntimeError, match="injected TransformerLens"):
            eap_discover_circuit(
                context, {"data": _eap_data(context), "scorer": scorer}, params, "tl-eap"
            )
        assert (
            model.cfg.use_attn_result,
            model.cfg.use_split_qkv_input,
            model.cfg.use_hook_mlp_in,
        ) == before_flags
        return
    output = eap_discover_circuit(
        context, {"data": _eap_data(context), "scorer": scorer}, params, "tl-eap"
    )
    assert output["attributions"].payload["rows"][0]["score"] >= 0
    assert (
        model.cfg.use_attn_result,
        model.cfg.use_split_qkv_input,
        model.cfg.use_hook_mlp_in,
    ) == before_flags
    if full_graph:
        assert len(output["attributions"].payload["rows"]) > 1
        assert output["circuit"].payload["candidate_graph_fingerprint"]
