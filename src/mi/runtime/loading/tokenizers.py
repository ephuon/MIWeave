from __future__ import annotations

from pathlib import Path
from typing import Any

import transformers

from mi.core.schema import EnvironmentConfig
from mi.runtime.tokenizer import TokenizerHandle, tokenizer_handle
from mi.runtime.toy import NumericTokenizer, ToyTokenizer

from .tiny import _BUILTIN_SOURCES
from .transformer_lens import _read_transformer_lens_config


def _load_tokenizer(environment: EnvironmentConfig) -> TokenizerHandle:
    tokenizer_config = environment.tokenizer
    model_config = environment.model
    configured_source = tokenizer_config.source
    source = (
        model_config.source
        if configured_source is None or configured_source == "inherit"
        else configured_source
    )
    revision = (
        model_config.revision
        if tokenizer_config.revision in {None, "inherit"}
        else tokenizer_config.revision
    )
    local_tl_config = (
        _read_transformer_lens_config(model_config.source)
        if model_config.backend == "transformer_lens" and source == model_config.source
        else None
    )
    tokenizer: Any
    if local_tl_config is not None:
        tokenizer = NumericTokenizer(vocab_size=int(local_tl_config["d_vocab"]))
        resolved_source = f"{Path(model_config.source).resolve()}#numeric-tokenizer"
        resolved_revision = revision or "local"
    elif model_config.source in _BUILTIN_SOURCES and source == model_config.source:
        tokenizer = ToyTokenizer(vocab_size=64)
        resolved_source = f"{model_config.source}#tokenizer"
        resolved_revision = revision or "builtin-v1"
    else:
        kwargs: dict[str, Any] = {
            "local_files_only": not environment.runtime.allow_network,
            "trust_remote_code": model_config.trust_remote_code,
        }
        if revision:
            kwargs["revision"] = revision
        tokenizer = transformers.AutoTokenizer.from_pretrained(source, **kwargs)
        tokenizer.padding_side = tokenizer_config.padding_side
        tokenizer.truncation_side = tokenizer_config.truncation_side
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        resolved_source = str(Path(source).resolve()) if Path(source).is_absolute() else source
        resolved_revision = revision or "local"
    return tokenizer_handle(
        tokenizer,
        source=resolved_source,
        revision=resolved_revision,
        backend="transformers",
        padding_side=tokenizer_config.padding_side,
        truncation_side=tokenizer_config.truncation_side,
    )
