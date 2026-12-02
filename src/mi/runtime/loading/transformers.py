from __future__ import annotations

from typing import Any

import torch
import transformers

from mi.core.schema import EnvironmentConfig

from .devices import resolve_dtype
from .numeric_compatibility import _apply_transformers_compatibility


def _apply_model_config_overrides(config: Any, overrides: dict[str, Any]) -> Any:
    for name, value in overrides.items():
        if not hasattr(config, name):
            raise ValueError(f"model config has no field {name!r}")
        setattr(config, name, value)
    return config


def _model_loading_kwargs(environment: EnvironmentConfig) -> dict[str, Any]:
    model = environment.model
    kwargs: dict[str, Any] = {
        "local_files_only": not environment.runtime.allow_network,
        "trust_remote_code": model.trust_remote_code,
    }
    if model.revision:
        kwargs["revision"] = model.revision
    if environment.runtime.dtype != "auto":
        kwargs["torch_dtype"] = resolve_dtype(environment.runtime.dtype)
    if model.attention_implementation is not None:
        kwargs["attn_implementation"] = model.attention_implementation
    return kwargs


def _load_transformers_model(environment: EnvironmentConfig) -> torch.nn.Module:
    from .tiny import _BUILTIN_SOURCES, _builtin_model

    source = environment.model.source
    if source in _BUILTIN_SOURCES:
        model = _builtin_model(source, environment.model.config_overrides)
        return _apply_transformers_compatibility(model, environment)
    kwargs = _model_loading_kwargs(environment)
    config = transformers.AutoConfig.from_pretrained(source, **kwargs)
    _apply_model_config_overrides(config, environment.model.config_overrides)
    if config.model_type == "bert":
        model = transformers.AutoModelForMaskedLM.from_pretrained(source, config=config, **kwargs)
    elif config.model_type in {
        "gpt2",
        "gptj",
        "gpt_neo",
        "llama",
        "mistral",
        "phi",
        "gemma",
        "gemma2",
        "qwen2",
    }:
        model = transformers.AutoModelForCausalLM.from_pretrained(source, config=config, **kwargs)
    else:
        raise ValueError(f"unsupported Transformers architecture: {config.model_type}")
    return _apply_transformers_compatibility(model, environment)
