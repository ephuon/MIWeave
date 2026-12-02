import pytest

from mi.data.token_layout import PositionSelector, TokenLayout, TokenSpan
from mi.runtime.tokenizer import tokenizer_handle
from mi.runtime.toy import ToyTokenizer


def test_last_ignores_left_and_right_padding() -> None:
    left = TokenLayout((0, 5, 6), (0, 1, 1))
    right = TokenLayout((5, 6, 0), (1, 1, 0))
    assert PositionSelector("last").select(left) == (2,)
    assert PositionSelector("last").select(right) == (1,)


def test_question_last_uses_logical_span() -> None:
    layout = TokenLayout(
        (1, 2, 3, 4),
        (1, 1, 1, 1),
        spans={"question": (TokenSpan(1, 3, "question"),)},
    )
    assert PositionSelector("question_last").select(layout) == (2,)


def test_damaged_span_fails() -> None:
    with pytest.raises(ValueError):
        TokenLayout((1, 2), (1, 1), spans={"subject": (TokenSpan(1, 3, "subject"),)})


def _tokenizer(*, padding_side: str = "right", truncation_side: str = "right"):
    return tokenizer_handle(
        ToyTokenizer(),
        source="toy",
        revision="builtin-v1",
        backend="toy",
        padding_side=padding_side,
        truncation_side=truncation_side,
    )


def test_materialized_prompt_and_generated_spans_are_separate() -> None:
    layout = _tokenizer().materialize("abc", generated_text="de")[0]
    assert PositionSelector("prompt").select(layout) == (0, 1, 2)
    assert PositionSelector("generated").select(layout) == (3, 4)
    assert layout.sequence_role == "combined"
    assert layout.prompt_length == 3


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_materialization_respects_padding_side(padding_side: str) -> None:
    layout = _tokenizer(padding_side=padding_side).materialize(
        "ab",
        max_length=5,
        padding="max_length",
    )[0]
    assert len(layout.input_ids) == 5
    assert PositionSelector("last").select(layout) == ((4,) if padding_side == "left" else (1,))
    assert layout.padding_mask == tuple(1 - value for value in layout.attention_mask)


def test_required_span_destroyed_by_truncation_is_rejected() -> None:
    with pytest.raises(ValueError, match="required span"):
        _tokenizer().materialize(
            "abcdef",
            logical_spans={"subject": [(4, 6)]},
            max_length=3,
            overflow_mode="truncate",
        )


def test_chunk_materialization_tracks_stable_chunk_coordinates() -> None:
    layouts = _tokenizer().materialize(
        "abcdef",
        max_length=4,
        overflow_mode="chunk",
        overlap_tokens=1,
    )
    assert len(layouts) == 2
    assert [layout.chunk_index for layout in layouts] == [0, 1]
    assert all(layout.chunk_count == 2 for layout in layouts)
    assert layouts[0].input_ids[-1] == layouts[1].input_ids[0]


class _BoundaryMergingTokenizer:
    """Minimal byte-level-style tokenizer whose spaces merge into the next token."""

    vocab_size = 4096
    pad_token_id = 0
    eos_token_id = 1
    mask_token_id = None
    special_tokens_map = {"pad_token": "<pad>", "eos_token": "<eos>"}

    def __init__(self) -> None:
        self._piece_ids = {"<pad>": 0, "<eos>": 1}
        self._id_pieces = {value: key for key, value in self._piece_ids.items()}

    def _pieces(self, text: str) -> list[tuple[str, tuple[int, int]]]:
        pieces: list[tuple[str, tuple[int, int]]] = []
        cursor = 0
        while cursor < len(text):
            start = cursor
            if text[cursor].isspace():
                while cursor < len(text) and text[cursor].isspace():
                    cursor += 1
                if cursor < len(text):
                    while cursor < len(text) and not text[cursor].isspace():
                        cursor += 1
            else:
                while cursor < len(text) and not text[cursor].isspace():
                    cursor += 1
            pieces.append((text[start:cursor], (start, cursor)))
        return pieces

    def _id(self, piece: str) -> int:
        if piece not in self._piece_ids:
            token_id = len(self._piece_ids)
            self._piece_ids[piece] = token_id
            self._id_pieces[token_id] = piece
        return self._piece_ids[piece]

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        values = [self._id(piece) for piece, _ in self._pieces(text)]
        return ([self.eos_token_id, *values] if add_special_tokens else values)

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, list]:
        pieces = self._pieces(text)
        input_ids = [self._id(piece) for piece, _ in pieces]
        offsets = [offset for _, offset in pieces]
        if add_special_tokens:
            input_ids = [self.eos_token_id, *input_ids]
            offsets = [(0, 0), *offsets]
        result: dict[str, list] = {"input_ids": input_ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        pieces = [self._id_pieces[value] for value in ids]
        if skip_special_tokens:
            pieces = [piece for piece in pieces if piece not in {"<pad>", "<eos>"}]
        return "".join(pieces)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id_pieces[value] for value in ids]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._piece_ids)


_ROME_CONTEXT_TEMPLATES = [
    "{}",
    "The U.\n. {}",
    "The New at 9. {}",
    "In this was a. {}",
    "The New York\n. {}",
    "The first of\n. {}",
    "The following the_. {}",
    "The first of a. {}",
    "The New York a. {}",
    "The following\nA. {}",
    "The U.\n. {}",
    'A few\nThe following\n"I\n. {}',
    'The U.\nThe U\n"I. {}',
    '"The "It\nThe first\n-. {}',
    'A few\nIn this is a/". {}',
    'In a/\nThis is it\n". {}',
    'I\'m\nIn the-\nThe ". {}',
    'In a guest\nA man:\n". {}',
    'I was the-\nThe U\n-. {}',
    "The following the_I\nThe first-. {}",
    "The following the_I\nA\nThe. {}",
]


def _boundary_tokenizer_handle(tokenizer=None):
    return tokenizer_handle(
        tokenizer or _BoundaryMergingTokenizer(),
        source="boundary-merging",
        revision="test-v1",
        backend="transformers",
        padding_side="right",
        truncation_side="right",
    )


def test_subject_last_uses_full_text_offsets_for_prefixed_rome_contexts() -> None:
    tokenizer = _BoundaryMergingTokenizer()
    handle = _boundary_tokenizer_handle(tokenizer)
    subject = "LeBron James"
    prompt = f"{subject} plays the sport of"
    legacy_mismatches = 0

    for template in _ROME_CONTEXT_TEMPLATES:
        text = template.format(prompt)
        layout = handle.layout(text, subject=subject)
        selected = PositionSelector("subject_last").select(layout)[0]
        assert layout.tokens[selected] == " James"

        start = text.index(subject)
        end = start + len(subject)
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = encoded["offset_mapping"]
        expected_raw = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if token_start < end and token_end > start
        ][-1]
        assert selected == expected_raw + 1  # The fake tokenizer prepends one special token.

        prefix = text[:start]
        legacy = (
            len(tokenizer.encode(prefix, add_special_tokens=False))
            + len(tokenizer.encode(subject, add_special_tokens=False))
        )
        legacy_mismatches += legacy != selected

    assert legacy_mismatches == 20


def test_custom_tokenizer_without_offsets_fails_only_for_requested_spans() -> None:
    class NoOffsetTokenizer(_BoundaryMergingTokenizer):
        def __call__(self, *args, **kwargs):
            raise NotImplementedError("offset mappings unavailable")

    handle = _boundary_tokenizer_handle(NoOffsetTokenizer())
    assert handle.layout("plain text").input_ids
    with pytest.raises(ValueError, match="full-text offset mappings"):
        handle.layout("prefix subject", subject="subject")
