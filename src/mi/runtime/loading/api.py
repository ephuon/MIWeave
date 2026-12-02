from __future__ import annotations

import torch

from mi.core.schema import EnvironmentConfig, ModelConfig
from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.handle import ModelHandle
from mi.runtime.model_runtime import ModelRuntime, ToyAdapter, transformers_runtime
from mi.runtime.tokenizer import tokenizer_handle
from mi.runtime.toy import ToyLM, ToyTokenizer

from .devices import resolve_device, resolve_dtype
from .tokenizers import _load_tokenizer
from .transformer_lens import _load_transformer_lens_model
from .transformers import _load_transformers_model


def load_model_runtime(environment: EnvironmentConfig) -> ModelRuntime:
    device = resolve_device(environment.runtime.device)
    requested_dtype = resolve_dtype(environment.runtime.dtype)
    model_config = environment.model
    if model_config.backend == "toy":
        if model_config.source != "toy":
            raise ValueError("toy backend requires source='toy'")
        model: torch.nn.Module = ToyLM().to(device=device)
        model.eval()
        handle = ModelHandle.from_model(
            model,
            source="toy",
            revision=model_config.revision or "builtin-v1",
            backend="toy",
        )
        tokenizer = tokenizer_handle(
            ToyTokenizer(),
            source="toy",
            revision="builtin-v1",
            backend="toy",
            padding_side=environment.tokenizer.padding_side,
            truncation_side=environment.tokenizer.truncation_side,
        )
        return ModelRuntime(
            handle=handle,
            tokenizer=tokenizer,
            adapter=ToyAdapter(handle),
            device=device,
            dtype=next(model.parameters()).dtype,
        )
    if model_config.backend == "transformer_lens":
        model = _load_transformer_lens_model(environment)
        model.eval()
        actual_dtype = next(model.parameters()).dtype
        handle = ModelHandle.from_model(
            model,
            source=model_config.source,
            revision=model_config.revision or "builtin-v1",
            backend="transformer_lens",
        )
        tokenizer = _load_tokenizer(environment)
        return ModelRuntime(
            handle=handle,
            tokenizer=tokenizer,
            adapter=TransformerLensAdapter(model),
            device=device,
            dtype=actual_dtype,
        )
    if model_config.backend != "transformers":
        raise ValueError(f"unsupported model backend: {model_config.backend}")
    model = _load_transformers_model(environment)
    if environment.runtime.dtype == "auto":
        actual_dtype = next(model.parameters()).dtype
        model.to(device=device)
    else:
        actual_dtype = requested_dtype
        loaded_dtype = next(model.parameters()).dtype
        # from_pretrained(torch_dtype=...) has already converted model weights.
        # Repeating dtype in Module.to would also downcast floating-point buffers
        # that Transformers intentionally keeps in fp32 (for example RoPE state),
        # which changes Ascend logits even though parameter values are identical.
        if loaded_dtype == actual_dtype:
            model.to(device=device)
        else:
            model.to(device=device, dtype=actual_dtype)
    model.eval()
    handle = ModelHandle.from_model(
        model,
        source=model_config.source,
        revision=model_config.revision or "local",
        backend="transformers",
        runtime_config={
            **(
                {"attention_implementation": model_config.attention_implementation}
                if model_config.attention_implementation is not None
                else {}
            ),
            **(
                {"layer_norm_implementation": model_config.layer_norm_implementation}
                if model_config.layer_norm_implementation != "native"
                else {}
            ),
        },
    )
    tokenizer = _load_tokenizer(environment)
    return transformers_runtime(
        handle,
        tokenizer,
        device=device,
        dtype=actual_dtype,
    )


def environment_for_model(environment: EnvironmentConfig, model: ModelConfig) -> EnvironmentConfig:
    """Bind shared runtime/tokenizer settings to one named model resource."""
    return environment.model_copy(update={"model": model, "models": {}})


def load_environment_model_runtimes(
    environment: EnvironmentConfig,
) -> tuple[ModelRuntime, dict[str, ModelRuntime]]:
    primary = load_model_runtime(environment)
    named: dict[str, ModelRuntime] = {}
    for name, model in environment.models.items():
        runtime = load_model_runtime(environment_for_model(environment, model))
        if runtime.tokenizer.fingerprint != primary.tokenizer.fingerprint:
            raise ValueError(
                f"named model {name!r} does not resolve to the shared tokenizer fingerprint; "
                "set environment.tokenizer.source and revision explicitly"
            )
        named[name] = runtime
    return primary, named
