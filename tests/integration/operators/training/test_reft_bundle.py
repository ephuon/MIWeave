from __future__ import annotations

from pathlib import Path

import torch

from mi.core.executor import build_context
from mi.data.token_layout import TokenLayout, TokenSpan
from mi.models.bundles import load_derived_model_bundle
from mi.operators.expansion import reft_train_intervention
from mi.runtime.toy import DatasetResource, dataset_fingerprint
from tests.fixtures.expansion_dag import _config


def test_loreft_trains_overlay_without_mutating_base_and_reloads(tmp_path: Path) -> None:
    context = build_context(_config(tmp_path), tmp_path / "expansion.yaml")
    records = [
        {"id": "one", "input": "abcdef"},
        {"id": "two", "input": "ghijkl"},
    ]
    layouts = {}
    for record in records:
        ids = context.tokenizer.encode(record["input"], add_special_tokens=False)
        layouts[record["id"]] = (
            TokenLayout(
                tuple(ids),
                tuple(1 for _ in ids),
                tuple(f"<{value}>" for value in ids),
                spans={"prompt_span": (TokenSpan(0, 2, "prompt_span"),)},
                prompt_length=2,
            ),
        )
    template = context.datasets["records"]
    data = DatasetResource(
        "loreft",
        records,
        dataset_fingerprint(records),
        template.config,
        layouts,
    )
    before = {
        name: value.detach().clone() for name, value in context.model.model.named_parameters()
    }
    outputs = reft_train_intervention(
        context,
        {"data": data},
        {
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
            "epochs": 2,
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
        },
        "loreft",
    )
    intervention = outputs["intervention"].payload
    assert len(intervention["epoch_losses"]) == 2
    assert torch.isfinite(torch.tensor(intervention["epoch_losses"])).all()
    assert all(
        torch.equal(before[name], value) for name, value in context.model.model.named_parameters()
    )
    derived = outputs["model"].payload
    assert derived.model.reft_overlays
    reloaded = load_derived_model_bundle(Path(outputs["model"].storage_location), context.model)
    assert reloaded.fingerprint == derived.fingerprint
    assert reloaded.model.reft_overlays
