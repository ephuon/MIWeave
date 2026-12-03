from __future__ import annotations

from dataclasses import replace

import pytest

from mi.runtime.tokenizer import tokenizer_handle
from mi.runtime.toy import ToyTokenizer
from mi.webui.display import token_display


class OffsetTokenizer:
    """Deterministic offset fixture with a leading special token."""
    vocab_size = 65536
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens=False):
        values = [ord(char) + 2 for char in text]
        return [1, *values] if add_special_tokens else values

    def convert_ids_to_tokens(self, ids):
        return ["<bos>" if value == 1 else chr(value - 2) if value >= 2 else "<pad>"
                for value in ids]

    def __call__(self, text, *, add_special_tokens=False, **kwargs):
        offsets = [(i, i + 1) for i in range(len(text))]
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens),
                "offset_mapping": [(0, 0), *offsets] if add_special_tokens else offsets}


def handle(native, *, padding_side="right", truncation_side="right"):
    return tokenizer_handle(native, source="test", revision="v1", backend="test",
                            padding_side=padding_side, truncation_side=truncation_side)


@pytest.mark.parametrize("native", [OffsetTokenizer(), ToyTokenizer()])
def test_repeated_text_whitespace_and_newlines(native):
    tokenizer = handle(native)
    value = "ab ab\n  a\t"
    layout = tokenizer.materialize(value, add_special_tokens=False)[0]
    display = token_display(value, layout, tokenizer, add_special_tokens=False)
    assert "".join(a + b for a, b in zip(display.before, display.pieces, strict=True)) == value
    assert len(display.pieces) == len(layout.valid_positions)
    assert "verified" in display.note


@pytest.mark.parametrize("value", [[1, 4, 7], {"input_ids": [1, 4, 7]}])
def test_pretokenized_display_never_reencodes(value):
    from mi.data.token_layout import TokenLayout

    class NoEncoding:
        def encode(self, *args, **kwargs):
            pytest.fail("Pretokenized inputs must not be encoded for display")

    layout = TokenLayout((1, 4, 7), (1, 1, 1), tokens=("<bos>", "a", "b"))
    display = token_display(value, layout, NoEncoding(), add_special_tokens=False)
    assert display.pieces == layout.tokens
    assert "Reliable text alignment is unavailable" in display.note


@pytest.mark.parametrize("padding_side", ["left", "right"])
@pytest.mark.parametrize("truncation_side", ["left", "right"])
def test_offsets_chinese_special_tokens_padding_and_truncation(padding_side, truncation_side):
    tokenizer = handle(
        OffsetTokenizer(), padding_side=padding_side, truncation_side=truncation_side,
    )
    value = "中文 中文\n"
    padded = tokenizer.materialize(value, add_special_tokens=True, padding="max_length",
                                   max_length=16)[0]
    display = token_display(value, padded, tokenizer, add_special_tokens=True)
    assert display.pieces == ("<bos>", *value)
    assert len(display.pieces) < len(padded.input_ids)
    truncated = tokenizer.materialize(value, add_special_tokens=True, max_length=4,
                                      overflow_mode="truncate")[0]
    display = token_display(value, truncated, tokenizer, add_special_tokens=True)
    expected = ("<bos>", *value[:3]) if truncation_side == "right" else tuple(value[-4:])
    assert display.pieces == expected and display.trailing == ""
    assert "verified" in display.note


@pytest.mark.parametrize("text", ["中文", "a<mask>b", "<55>", ""])
def test_toy_unreliable_alignment_uses_native_fragments(text):
    tokenizer = handle(ToyTokenizer())
    layout = tokenizer.materialize(text, add_special_tokens=False)[0]
    display = token_display(text, layout, tokenizer, add_special_tokens=False)
    assert display.pieces == layout.tokens
    assert "Reliable text alignment is unavailable" in display.note


def test_mismatched_ids_and_ambiguous_overlapping_offsets_fall_back():
    tokenizer = handle(OffsetTokenizer())
    layout = tokenizer.materialize("ab ab", add_special_tokens=False)[0]
    wrong = replace(layout, input_ids=(12, *layout.input_ids[1:]))
    assert "Reliable text alignment is unavailable" in token_display(
        "ab ab", wrong, tokenizer, add_special_tokens=False,
    ).note

    class Overlapping(OffsetTokenizer):
        def __call__(self, text, **kwargs):
            result = super().__call__(text, **kwargs)
            result["offset_mapping"][1] = (0, 1)
            return result

    assert "Reliable text alignment is unavailable" in token_display(
        "ab ab", layout, handle(Overlapping()), add_special_tokens=False,
    ).note


def test_offset_gaps_preserve_whitespace_without_assigning_it_to_a_token():
    class Gaps(OffsetTokenizer):
        def encode(self, text, *, add_special_tokens=False):
            return super().encode(text.replace(" ", ""), add_special_tokens=add_special_tokens)

        def __call__(self, text, **kwargs):
            return {"input_ids": self.encode(text),
                    "offset_mapping": [(i, i + 1) for i, char in enumerate(text) if char != " "]}

    tokenizer = handle(Gaps())
    value = " a  b "
    layout = tokenizer.materialize(value, add_special_tokens=False)[0]
    display = token_display(value, layout, tokenizer, add_special_tokens=False)
    assert display.pieces == ("a", "b")
    assert display.before == (" ", "  ") and display.trailing == " "
