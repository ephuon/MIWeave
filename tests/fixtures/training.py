from __future__ import annotations

from tests.expansion_helpers import (
    dataset,
)


def _training_data(context, *, span_name: str):
    records = [{"id": "one", "input": "abcdef"}, {"id": "two", "input": "ghijkl"}]
    spans = {
        record["id"]: {span_name: (0, 2) if span_name == "prompt_span" else (2, 6)}
        for record in records
    }
    return dataset(context, records, spans=spans)


def _reft_params(**overrides):
    return {
        "method": "loreft",
        "component": "layer.output",
        "layers": [0],
        "rank": 2,
        "positions": {
            "prefix_count": 1,
            "suffix_count": 1,
            "short_prompt_policy": "paper_balanced_truncate",
        },
        "share_across_positions": False,
        "dropout": 0.0,
        "epochs": 1,
        "learning_rate": 0.01,
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "weight_decay": 0.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "warmup_ratio": 0.0,
        "lr_scheduler": "linear",
        "max_grad_norm": 1.0,
        "shuffle": False,
        "drop_last": False,
        **overrides,
    }


def _finetune_params(**overrides):
    return {
        "target_layer": 0,
        "target_component": "layer.output",
        "strength": 1.0,
        "tokens": "all_valid",
        "schedule": "every_training_forward",
        "adapter": {
            "type": "lora",
            "rank": 2,
            "alpha": 4,
            "dropout": 0.0,
            "target_modules": ["c_attn"],
            "bias": "none",
        },
        "epochs": 1,
        "learning_rate": 0.001,
        "batch_size": 1,
        "gradient_accumulation_steps": 1,
        "optimizer": "adamw",
        "scheduler": "linear",
        "checkpoint_policy": "final_only",
        **overrides,
    }
