import pytest
import torch

from mi.core.schema import DatasetConfig, TokenizerConfig
from mi.operators.shared.interventions import _direction_replacement, _resolve_direction_plan_tokens
from mi.runtime.datasets import logical_spans, materialize_dataset_layouts
from mi.runtime.tokenizer import tokenizer_handle
from tests.fixtures.masked_layout import _SpecialTokenToyTokenizer


def test_boundary_reference_obeys_special_tokens_padding_and_direction_formula():
    tokenizer = tokenizer_handle(
        _SpecialTokenToyTokenizer(),
        source="builtin://special-token-toy",
        revision="v1",
        backend="transformers",
        padding_side="left",
        truncation_side="left",
    )
    layouts = materialize_dataset_layouts(
        [{"id": "a", "input": "<4><5><6>", "steering_boundary": {"start": 1, "end": 2}}],
        dataset_config=DatasetConfig(
            source="unused",
            loader="jsonl",
            tokenization={
                "special_tokens": "tokenizer_default",
                "padding": "max_length",
            },
        ),
        tokenizer_config=TokenizerConfig(source="inherit", max_length=7, padding_side="left"),
        tokenizer=tokenizer,
        span_fields=frozenset({"steering_boundary"}),
    )
    layout = layouts["a"][0]
    assert layout.attention_mask == (0, 0, 1, 1, 1, 1, 1)
    plan = {
        "kind": "direction_addition",
        "tokens": {"mode": "from_span_start", "field": "steering_boundary"},
        "direction": {"values": [1.0, -2.0]},
        "strength": 0.5,
    }
    resolved = _resolve_direction_plan_tokens([plan], layout, phase="prompt")[0]
    assert resolved["_resolved_token_positions"] == [4, 5, 6]
    value = torch.zeros(1, 7, 2)
    actual = _direction_replacement(resolved, torch.tensor([layout.attention_mask]))(value)
    expected = value.clone()
    expected[:, 4:, :] = torch.tensor([0.5, -1.0])
    torch.testing.assert_close(actual, expected)
    assert _resolve_direction_plan_tokens([plan], layout, phase="decode")[0][
        "_resolved_token_positions"
    ] == [0]


def test_only_explicit_or_legacy_named_fields_are_spans():
    assert logical_spans({"id": "a", "interval": [1, 2], "answer_span": [2, 3]}) == {
        "answer_span": [(2, 3)],
    }
    with pytest.raises(ValueError, match="a.*missing required span fields.*boundary"):
        logical_spans({"id": "a"}, span_fields=frozenset({"boundary"}))
