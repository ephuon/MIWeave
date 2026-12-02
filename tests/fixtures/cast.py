from pathlib import Path

import torch
from transformers import BertTokenizer, LlamaConfig, LlamaForCausalLM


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
