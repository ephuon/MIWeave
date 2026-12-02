from __future__ import annotations

from pathlib import Path

import pytest

from mi.core.schema import DatasetConfig, TokenizerConfig
from mi.operators.observation.compute_activation_frequency import operator as paper_operators
from mi.operators.observation.compute_activation_frequency.operator import (
    compute_activation_frequency,
)
from mi.runtime.datasets import materialize_dataset_layouts
from mi.runtime.toy import DatasetResource
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_context
from tests.fixtures.masked_layout import _assert_layout_calls as _assert_layout_calls
from tests.fixtures.masked_layout import _context as _context
from tests.fixtures.masked_layout import _dataset as _dataset
from tests.fixtures.masked_layout import _runtime as _runtime
from tests.fixtures.masked_layout import _SpecialTokenToyTokenizer as _SpecialTokenToyTokenizer
from tests.fixtures.masked_layout import _spy_forward as _spy_forward

pytest.importorskip("transformers")


@pytest.mark.integration
def test_activation_frequency_uses_materialized_layout_mask_and_valid_token_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime()
    dataset_config = DatasetConfig.model_validate(
        {
            "source": "./unused.jsonl",
            "loader": "jsonl",
            "groups": {"language": "language"},
            "tokenization": {
                "special_tokens": "tokenizer_default",
                "padding": "max_length",
                "overflow": {"mode": "truncate"},
            },
        },
        strict=True,
    )
    tokenizer_config = TokenizerConfig.model_validate(
        {
            "source": "inherit",
            "max_length": 6,
            "padding_side": "right",
            "truncation_side": "right",
        },
        strict=True,
    )
    records = [
        {
            "id": "sample-1",
            "input": "<5><6>",
            "_groups": {"language": "en"},
        }
    ]
    layouts = materialize_dataset_layouts(
        records,
        dataset_config=dataset_config,
        tokenizer_config=tokenizer_config,
        tokenizer=runtime.tokenizer,
    )
    data = DatasetResource("corpus", records, "data-v1", dataset_config, layouts)
    calls = _spy_forward(monkeypatch, runtime)

    output = paper_operators.compute_activation_frequency(
        _context(tmp_path, runtime, data),
        {"data": data},
        {
            "component": "mlp.post_activation",
            "layers": [0],
            "group_by": "language",
            "condition": {"op": "gt", "value": 0.0},
        },
        "frequency",
    )["frequency"].payload

    layout = layouts["sample-1"][0]
    assert output["token_counts"] == {"en": sum(layout.attention_mask)}
    _assert_layout_calls(calls, layout.input_ids, layout.attention_mask, [1])


def test_frequency_rejects_missing_record_group_and_restores_state(tmp_path) -> None:
    context = toy_context(tmp_path)
    data = context.datasets["records"]
    data.records[0]["_groups"] = {}
    context.model_runtime.model.train()
    before = snapshot_model(context.model_runtime.model)
    with pytest.raises(ValueError, match="record has no group value"):
        compute_activation_frequency(
            context,
            {"data": data},
            {"component": "mlp.post_activation", "layers": [0], "group_by": "label"},
            "missing-group",
        )
    assert_model_unchanged(context.model_runtime.model, before)
