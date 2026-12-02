from __future__ import annotations

from dataclasses import dataclass

import transformers

from mi.core.schema import EnvironmentConfig
from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.adapters.transformers import transformers_capabilities
from mi.models.coordinates import ModelCapabilities, ModelComponent

from .transformer_lens import _read_transformer_lens_config
from .transformers import _apply_model_config_overrides, _model_loading_kwargs


@dataclass(frozen=True)
class RuntimeModelMetadata:
    family: str
    num_layers: int
    capabilities: ModelCapabilities


def inspect_model_environment(environment: EnvironmentConfig) -> RuntimeModelMetadata:
    model = environment.model
    if model.backend == "toy":
        if model.source != "toy":
            raise ValueError("toy backend requires source='toy'")
        return RuntimeModelMetadata(
            family="toy",
            num_layers=3,
            capabilities=ModelCapabilities(
                frozenset(ModelComponent),
                supports_intermediate_logits=True,
                supports_kv_cache_intervention=False,
                supports_weight_updates=True,
                supports_mlp_unit_intervention=True,
                supports_attention_capture=True,
                supports_residual_intervention=True,
                supports_residual_writer_inventory=True,
                supports_output_projection=True,
                supports_attention_head_intervention=True,
                supports_checkpoint_restore=True,
                supports_representation_training=True,
            ),
        )
    if model.backend == "transformer_lens":
        try:
            import transformer_lens  # type: ignore[import-untyped]  # noqa: F401
        except ImportError as error:
            raise ValueError("transformer-lens==2.18.0 is not installed") from error
        if model.source == "builtin://tiny-tlens-gpt2":
            return RuntimeModelMetadata(
                family="transformer_lens_gpt2",
                num_layers=2,
                capabilities=TransformerLensAdapter(object()).capabilities,
            )
        local_config = _read_transformer_lens_config(model.source)
        if local_config is not None:
            return RuntimeModelMetadata(
                family="transformer_lens_gpt2",
                num_layers=int(local_config["n_layers"]),
                capabilities=TransformerLensAdapter(object()).capabilities,
            )
        return RuntimeModelMetadata(
            family="transformer_lens_gpt2",
            num_layers=12,
            capabilities=TransformerLensAdapter(object()).capabilities,
        )
    if model.backend != "transformers":
        raise ValueError(f"unsupported model backend: {model.backend}")
    if model.source == "builtin://tiny-gpt2":
        family, layers = "gpt2", 2
    elif model.source == "builtin://tiny-gptj":
        family, layers = "gptj", 3
    elif model.source == "builtin://tiny-bert":
        family, layers = "bert", 2
    elif model.source == "builtin://tiny-llama":
        family, layers = "llama", 2
    elif model.source == "builtin://tiny-mistral":
        family, layers = "mistral", 2
    elif model.source == "builtin://tiny-phi":
        family, layers = "phi", 2
    elif model.source == "builtin://tiny-gemma":
        family, layers = "gemma", 2
    elif model.source == "builtin://tiny-qwen2":
        family, layers = "qwen2", 2
    else:
        config = transformers.AutoConfig.from_pretrained(
            model.source,
            **_model_loading_kwargs(environment),
        )
        _apply_model_config_overrides(config, model.config_overrides)
        family = str(config.model_type)
        layers_value = getattr(config, "num_hidden_layers", None)
        if not isinstance(layers_value, int):
            layers_value = getattr(config, "n_layer", None)
        if not isinstance(layers_value, int) or layers_value < 1:
            raise ValueError("model config does not declare a positive block count")
        layers = layers_value
    return RuntimeModelMetadata(
        family=family,
        num_layers=layers,
        capabilities=transformers_capabilities(family),
    )
