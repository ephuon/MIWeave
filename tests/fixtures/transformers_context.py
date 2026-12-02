from __future__ import annotations

from typing import Any

import pytest
import torch

from mi.models.adapters.transformers import TransformersAdapter
from mi.models.handle import ModelHandle
from mi.runtime.model_runtime import ModelRuntime


def _with_transformers_model(context, model, *, device=None):
    target_device = context.model_runtime.device if device is None else torch.device(device)
    model = model.to(target_device)
    handle = ModelHandle.from_model(
        model,
        source="tiny-local",
        revision="fixture",
        backend="transformers",
    )
    runtime = ModelRuntime(
        handle=handle,
        tokenizer=context.tokenizer,
        adapter=TransformersAdapter(model),
        device=target_device,
        dtype=torch.float32,
    )
    context.model = handle
    context.model_runtime = runtime
    context.model_runtimes = {}
    return context


def _tiny_gpt2_context(context, *, heads=2, layers=1, device=None):
    transformers = pytest.importorskip("transformers")
    configuration = transformers.GPT2Config(
        vocab_size=64,
        n_embd=16,
        n_layer=layers,
        n_head=heads,
        n_positions=32,
        bos_token_id=0,
        eos_token_id=1,
    )
    configuration._attn_implementation = "eager"
    model = transformers.GPT2LMHeadModel(configuration).eval()
    return _with_transformers_model(context, model, device=device)


def _tiny_llama_context(context, *, device=None):
    transformers = pytest.importorskip("transformers")
    model = transformers.LlamaForCausalLM(
        transformers.LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            bos_token_id=0,
            eos_token_id=1,
        )
    ).eval()
    return _with_transformers_model(context, model, device=device)


def _tiny_transformers_context(context: Any) -> Any:
    return _tiny_gpt2_context(context, heads=2, layers=2)
