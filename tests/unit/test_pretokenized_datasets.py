from __future__ import annotations

import pytest

from mi.core.schema import DatasetConfig, TokenizerConfig
from mi.data.token_layout import TokenLayout
from mi.runtime.datasets import materialize_dataset_layouts


class _Tokenizer:
    def _tokens(self, ids: list[int]) -> tuple[str, ...]:
        return tuple(f"token-{value}" for value in ids)


def _layouts(record: dict[str, object], *, span_fields=frozenset()):
    return materialize_dataset_layouts(
        [record],
        dataset_config=DatasetConfig(
            source="fixed-blocks.jsonl",
            loader="jsonl",
            fields={"input_ids": "input_ids"},
        ),
        tokenizer_config=TokenizerConfig(source="inherit", max_length=8),
        tokenizer=_Tokenizer(),  # type: ignore[arg-type]
        span_fields=span_fields,
    )


def test_pretokenized_layout_preserves_exact_ids_and_valid_token_mask() -> None:
    layout = _layouts(
        {
            "id": "block-0",
            "input_ids": [1, 2, 9, 9],
            "attention_mask": [1, 1, 0, 0],
            "special_token_mask": [1, 0, 1, 1],
        }
    )["block-0"][0]
    assert layout.input_ids == (1, 2, 9, 9)
    assert layout.valid_positions == (0, 1)
    assert layout.padding_mask == (0, 0, 1, 1)
    assert layout.original_length == 2


@pytest.mark.parametrize(
    "record, message",
    [
        ({"id": "x", "attention_mask": [1]}, "requires input_ids"),
        ({"id": "x", "input_ids": [1, 2], "attention_mask": [1]}, "length"),
        ({"id": "x", "input_ids": [1], "attention_mask": [2]}, "binary"),
        ({"id": "x", "input_ids": list(range(9))}, "exceeds max_length"),
    ],
)
def test_invalid_pretokenized_layout_is_rejected(record: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _layouts(record)


def test_pretokenized_layout_preserves_answer_span():
    layout = _layouts({"id": "a", "input_ids": [1, 2, 3], "answer_span": [1, 3]})["a"][0]
    assert [(span.start, span.end) for span in layout.spans["answer_span"]] == [(1, 3)]


def test_pretokenized_layout_rejects_out_of_bounds_answer_span():
    with pytest.raises(ValueError, match="exceeds sequence length"):
        _layouts({"id": "a", "input_ids": [1, 2, 3], "answer_span": [3, 4]})


def test_pretokenized_explicit_boundary_uses_physical_coordinates():
    record = {
        "id": "a",
        "input_ids": [0, 1, 2, 3],
        "attention_mask": [0, 1, 1, 1],
        "steering_boundary": [2, 3],
        "unrelated_interval": [1, 3],
    }
    layout = _layouts(record, span_fields=frozenset({"steering_boundary"}))["a"][0]
    assert layout.spans["steering_boundary"][0].start == 2
    assert "unrelated_interval" not in layout.spans


@pytest.mark.parametrize("span", [[True, 2], {"start": 1, "end": False}, [2, 2], [-1, 1], [3, 4]])
def test_pretokenized_explicit_boundary_rejects_invalid_span(span):
    with pytest.raises(ValueError):
        _layouts(
            {"id": "a", "input_ids": [1, 2, 3], "steering_boundary": span},
            span_fields=frozenset({"steering_boundary"}),
        )


def _paired_layouts(left, right, *, tokenizer=None, span_fields=frozenset(), **extra):
    return materialize_dataset_layouts(
        [{"id": "pair", "input": {"left": left, "right": right}, **extra}],
        dataset_config=DatasetConfig(
            source="pairs.json", loader="json",
            pairing={"mode": "paired", "fields": ["left", "right"]},
        ),
        tokenizer_config=TokenizerConfig(max_length=8),
        tokenizer=tokenizer or _Tokenizer(),  # type: ignore[arg-type]
        span_fields=span_fields,
    )["pair"]


def test_paired_ids_are_not_encoded_and_each_side_has_its_own_layout():
    # _Tokenizer has no encode/materialize: any text round-trip would fail.
    pair = _paired_layouts([1, 4, 7], [1, 5, 6, 7])
    assert pair["left"][0].input_ids == (1, 4, 7)
    assert pair["right"][0].input_ids == (1, 5, 6, 7)
    assert pair["left"][0].member == "left"
    assert pair["right"][0].member == "right"
    assert pair["left"][0].attention_mask == (1, 1, 1)


def test_paired_objects_preserve_independent_masks_special_tokens_and_spans():
    pair = _paired_layouts(
        {"input_ids": [0, 1, 4, 7], "attention_mask": [0, 1, 1, 1],
         "special_token_mask": [0, 1, 0, 0], "answer_span": [3, 4]},
        {"input_ids": [1, 5, 7, 0], "attention_mask": [1, 1, 1, 0],
         "answer_span": [2, 3]},
        answer_span=[1, 2],
    )
    left, right = pair["left"][0], pair["right"][0]
    assert left.valid_positions == (1, 2, 3)
    assert right.valid_positions == (0, 1, 2)
    assert left.special_token_mask == (0, 1, 0, 0)
    assert right.special_token_mask == (0, 0, 0, 0)
    assert (left.spans["answer_span"][0].start, left.spans["answer_span"][0].end) == (3, 4)
    assert (right.spans["answer_span"][0].start, right.spans["answer_span"][0].end) == (2, 3)


def test_paired_member_can_supply_required_span_or_inherit_common_span():
    pair = _paired_layouts(
        {"input_ids": [1, 4, 7], "boundary": [2, 3]}, [1, 5, 7],
        span_fields=frozenset({"boundary"}), boundary=[1, 2],
    )
    assert pair["left"][0].spans["boundary"][0].start == 2
    assert pair["right"][0].spans["boundary"][0].start == 1
    pair = _paired_layouts(
        {"input_ids": [1, 4], "boundary": [1, 2]},
        {"input_ids": [1, 5, 7], "boundary": [2, 3]},
        span_fields=frozenset({"boundary"}),
    )
    assert pair["right"][0].spans["boundary"][0].start == 2


def test_paired_text_and_ids_can_be_mixed_without_reencoding_ids():
    class Tokenizer(_Tokenizer):
        def materialize(self, text, **kwargs):
            assert text == "ordinary text"
            assert kwargs["add_special_tokens"] is True
            return (TokenLayout((4, 5), (1, 1), member=kwargs["member"]),)

    pair = _paired_layouts("ordinary text", [1, 7], tokenizer=Tokenizer())
    assert pair["left"][0].input_ids == (4, 5)
    assert pair["right"][0].input_ids == (1, 7)


@pytest.mark.parametrize(
    "value, message",
    [
        ([], "must not be empty"), ([True, 1], "integers"),
        ([1.5], "integers"), ([-1], "non-negative"),
        (list(range(9)), "exceeds max_length"), (None, "member must be"),
        (42, "member must be"), ({"attention_mask": [1]}, "requires input_ids"),
        ({"input_ids": [1, 2], "attention_mask": [1]}, "length"),
        ({"input_ids": [1], "attention_mask": [0]}, "at least one valid"),
        ({"input_ids": [1], "attention_mask": [2]}, "binary"),
        ({"input_ids": [1], "special_token_mask": [0, 1]}, "special_token_mask"),
        ({"input_ids": [1], "answer_span": [1, 2]}, "exceeds sequence length"),
    ],
)
def test_invalid_paired_ids_report_member_instead_of_becoming_text(value, message):
    with pytest.raises(ValueError, match=f"paired member 'right'.*{message}"):
        _paired_layouts([1, 2], value)


@pytest.mark.parametrize("field", ["input_ids", "attention_mask", "special_token_mask"])
def test_paired_record_rejects_ambiguous_top_level_ids_or_masks(field):
    with pytest.raises(ValueError, match="not at record top level"):
        _paired_layouts([1, 4], [1, 5], **{field: [1, 1]})
