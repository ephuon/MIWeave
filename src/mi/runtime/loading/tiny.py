from __future__ import annotations

from typing import Any

import torch
import transformers

from .transformers import _apply_model_config_overrides

_BUILTIN_SOURCES = frozenset(
    {
        "builtin://tiny-gpt2",
        "builtin://tiny-gptj",
        "builtin://tiny-bert",
        "builtin://tiny-llama",
        "builtin://tiny-mistral",
        "builtin://tiny-phi",
        "builtin://tiny-gemma",
        "builtin://tiny-qwen2",
        "builtin://tiny-tlens-gpt2",
    }
)


def _builtin_model(
    source: str, config_overrides: dict[str, Any] | None = None
) -> torch.nn.Module:
    overrides = config_overrides or {}
    generator_state = torch.random.get_rng_state()
    torch.manual_seed(17)
    try:
        if source == "builtin://tiny-gpt2":
            gpt2_config = transformers.GPT2Config(
                vocab_size=64,
                n_embd=16,
                n_layer=2,
                n_head=2,
                n_positions=64,
                n_ctx=64,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.GPT2LMHeadModel(
                _apply_model_config_overrides(gpt2_config, overrides)
            )
        if source == "builtin://tiny-bert":
            bert_config = transformers.BertConfig(
                vocab_size=64,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=32,
                max_position_embeddings=64,
                pad_token_id=0,
                initializer_range=0.2,
            )
            return transformers.BertForMaskedLM(
                _apply_model_config_overrides(bert_config, overrides)
            )
        if source == "builtin://tiny-gptj":
            gptj_config = transformers.GPTJConfig(
                vocab_size=64,
                n_embd=16,
                n_layer=3,
                n_head=2,
                n_positions=64,
                rotary_dim=8,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.GPTJForCausalLM(
                _apply_model_config_overrides(gptj_config, overrides)
            )
        if source == "builtin://tiny-llama":
            llama_config = transformers.LlamaConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.LlamaForCausalLM(
                _apply_model_config_overrides(llama_config, overrides)
            )
        if source == "builtin://tiny-mistral":
            mistral_config = transformers.MistralConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.MistralForCausalLM(
                _apply_model_config_overrides(mistral_config, overrides)
            )
        if source == "builtin://tiny-phi":
            phi_config = transformers.PhiConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.PhiForCausalLM(
                _apply_model_config_overrides(phi_config, overrides)
            )
        if source == "builtin://tiny-gemma":
            gemma_config = transformers.GemmaConfig(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.GemmaForCausalLM(
                _apply_model_config_overrides(gemma_config, overrides)
            )
        if source == "builtin://tiny-qwen2":
            qwen2_config = transformers.Qwen2Config(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=1,
                pad_token_id=0,
                use_cache=True,
            )
            return transformers.Qwen2ForCausalLM(
                _apply_model_config_overrides(qwen2_config, overrides)
            )
    finally:
        torch.random.set_rng_state(generator_state)
    raise ValueError(f"unknown builtin model source: {source}")
