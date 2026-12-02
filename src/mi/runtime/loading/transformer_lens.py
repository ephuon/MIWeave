from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import transformers

from mi.core.schema import EnvironmentConfig

from .devices import resolve_device, resolve_dtype
from .transformers import _load_transformers_model

_TL_CONFIG_SCHEMA = "mi.transformer_lens_config/v1"


_TL_CONFIG_REQUIRED = frozenset(
    {
        "schema_version",
        "n_layers",
        "d_model",
        "n_ctx",
        "d_head",
        "n_heads",
        "d_mlp",
        "d_vocab",
        "act_fn",
        "normalization_type",
        "seed",
    }
)


def _read_transformer_lens_config(source: str) -> dict[str, Any] | None:
    path = Path(source)
    if not path.is_file() or path.suffix.lower() != ".json":
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != _TL_CONFIG_SCHEMA:
        return None
    missing = sorted(_TL_CONFIG_REQUIRED - set(payload))
    unknown = sorted(set(payload) - _TL_CONFIG_REQUIRED)
    if missing:
        raise ValueError(f"TransformerLens config is missing fields: {missing}")
    if unknown:
        raise ValueError(f"TransformerLens config has unknown fields: {unknown}")
    for field in ("n_layers", "d_model", "n_ctx", "d_head", "n_heads", "d_mlp", "d_vocab"):
        if not isinstance(payload[field], int) or payload[field] < 1:
            raise ValueError(f"TransformerLens config {field} must be a positive integer")
    if not isinstance(payload["seed"], int):
        raise ValueError("TransformerLens config seed must be an integer")
    return payload


def _load_transformer_lens_model(environment: EnvironmentConfig) -> torch.nn.Module:
    try:
        from transformer_lens import (  # type: ignore[import-untyped]
            HookedTransformer,
            HookedTransformerConfig,
        )
        from transformer_lens import loading_from_pretrained as tl_loading
    except ImportError as error:
        raise ValueError("transformer-lens==2.18.0 is required") from error
    source = environment.model.source
    if source == "builtin://tiny-tlens-gpt2":
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(23)
        try:
            config = HookedTransformerConfig(
                n_layers=2,
                d_model=16,
                n_ctx=64,
                d_head=8,
                n_heads=2,
                d_mlp=32,
                d_vocab=64,
                act_fn="gelu",
                normalization_type="LN",
                use_hook_mlp_in=True,
                device=str(resolve_device(environment.runtime.device)),
                seed=23,
            )
            return HookedTransformer(config)
        finally:
            torch.random.set_rng_state(generator_state)
    local_config = _read_transformer_lens_config(source)
    if local_config is not None:
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(int(local_config["seed"]))
        try:
            config = HookedTransformerConfig(
                n_layers=int(local_config["n_layers"]),
                d_model=int(local_config["d_model"]),
                n_ctx=int(local_config["n_ctx"]),
                d_head=int(local_config["d_head"]),
                n_heads=int(local_config["n_heads"]),
                d_mlp=int(local_config["d_mlp"]),
                d_vocab=int(local_config["d_vocab"]),
                d_vocab_out=int(local_config["d_vocab"]),
                act_fn=str(local_config["act_fn"]),
                normalization_type=local_config["normalization_type"],
                use_hook_mlp_in=True,
                device=str(resolve_device(environment.runtime.device)),
                dtype=resolve_dtype(environment.runtime.dtype),
                seed=int(local_config["seed"]),
            )
            return HookedTransformer(config)
        finally:
            torch.random.set_rng_state(generator_state)
    source_path = Path(source)
    if source_path.is_dir():
        hf_model = _load_transformers_model(environment)
        hf_config: Any = hf_model.config
        if hf_config.model_type != "gpt2":
            raise ValueError(
                "local TransformerLens checkpoints currently require GPT-2 architecture"
            )
        size = (int(hf_config.n_layer), int(hf_config.n_embd))
        if size not in {
            (12, 768),
            (24, 1024),
            (36, 1280),
            (48, 1600),
        }:
            raise ValueError(
                "local TransformerLens GPT-2 checkpoint has an unsupported size: "
                f"layers={size[0]} hidden={size[1]}"
            )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            source,
            local_files_only=True,
            trust_remote_code=environment.model.trust_remote_code,
        )
        dtype = resolve_dtype(environment.runtime.dtype)
        device = str(resolve_device(environment.runtime.device))
        cfg = tl_loading.get_pretrained_model_config(
            str(source_path),
            hf_cfg=hf_config.to_dict(),
            fold_ln=True,
            device=device,
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=environment.model.trust_remote_code,
        )
        state_dict = tl_loading.get_pretrained_state_dict(
            str(source_path),
            cfg,
            hf_model,
            dtype=dtype,
            local_files_only=True,
            trust_remote_code=environment.model.trust_remote_code,
        )
        model = HookedTransformer(
            cfg,
            tokenizer=tokenizer,
            move_to_device=False,
            default_padding_side="right",
        )
        model.load_and_process_state_dict(
            state_dict,
            fold_ln=True,
            center_writing_weights=True,
            center_unembed=True,
            fold_value_biases=True,
            refactor_factored_attn_matrices=False,
        )
        model.move_model_modules_to_device()
        return model
    if not environment.runtime.allow_network:
        raise ValueError(
            "non-builtin TransformerLens models require allow_network=true during loading"
        )
    return HookedTransformer.from_pretrained(
        source,
        device=str(resolve_device(environment.runtime.device)),
        dtype=resolve_dtype(environment.runtime.dtype),
    )
