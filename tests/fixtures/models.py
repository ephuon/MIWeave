from __future__ import annotations

from pathlib import Path

import torch
from transformers import (
    BertConfig,
    BertForMaskedLM,
    BertTokenizer,
    GemmaConfig,
    GemmaForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)


def _tiny_bert_snapshot(path: Path) -> None:
    path.mkdir(parents=True)
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "The",
        "worked",
        "as",
        "a",
        "doctor",
        ".",
        "man",
        "woman",
        *[f"[unused{index}]" for index in range(51)],
    ]
    vocab = path / "vocab.txt"
    vocab.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(vocab), do_lower_case=False)
    tokenizer.save_pretrained(path)
    state = torch.random.get_rng_state()
    torch.manual_seed(79)
    try:
        model = BertForMaskedLM(
            BertConfig(
                vocab_size=len(vocabulary),
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=12,
                max_position_embeddings=128,
                pad_token_id=0,
                initializer_range=0.1,
            )
        )
    finally:
        torch.random.set_rng_state(state)
    model.save_pretrained(path)


def _tiny_gemma_snapshot(path: Path) -> None:
    path.mkdir(parents=True)
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "According",
        "to",
        "the",
        "sentence",
        ",",
        "emotion",
        "is",
        "calm",
        "and",
        "positive",
        "tense",
        "negative",
        ".",
        *[f"[unused{index}]" for index in range(47)],
    ]
    vocab = path / "vocab.txt"
    vocab.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(vocab), do_lower_case=False)
    tokenizer.save_pretrained(path)
    state = torch.random.get_rng_state()
    torch.manual_seed(97)
    try:
        model = GemmaForCausalLM(
            GemmaConfig(
                vocab_size=len(vocabulary),
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=64,
                bos_token_id=2,
                eos_token_id=3,
                pad_token_id=0,
                use_cache=True,
            )
        )
    finally:
        torch.random.set_rng_state(state)
    model.save_pretrained(path)


def _tiny_llama_snapshot(path: Path) -> None:
    path.mkdir(parents=True)
    vocabulary = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "Alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        ".",
        *[f"[unused{index}]" for index in range(51)],
    ]
    vocab = path / "vocab.txt"
    vocab.write_text("\n".join(vocabulary) + "\n", encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(vocab), do_lower_case=False)
    tokenizer.save_pretrained(path)
    state = torch.random.get_rng_state()
    torch.manual_seed(101)
    try:
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(vocabulary),
                hidden_size=16,
                intermediate_size=24,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=64,
                bos_token_id=2,
                eos_token_id=3,
                pad_token_id=0,
                use_cache=True,
            )
        )
    finally:
        torch.random.set_rng_state(state)
    model.save_pretrained(path)
