from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class TokenSpan:
    start: int
    end: int
    role: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError("TokenSpan must be a non-empty half-open interval")


@dataclass(frozen=True)
class TokenLayout:
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    tokens: tuple[str, ...] = ()
    spans: dict[str, tuple[TokenSpan, ...]] = field(default_factory=dict)
    special_token_mask: tuple[int, ...] = ()
    padding_mask: tuple[int, ...] = ()
    prompt_length: int | None = None
    member: str | None = None
    sequence_role: Literal["prefill", "combined", "decode"] = "prefill"
    original_length: int | None = None
    truncated: bool = False
    chunk_index: int = 0
    chunk_count: int = 1

    def __post_init__(self) -> None:
        size = len(self.input_ids)
        if len(self.attention_mask) != size:
            raise ValueError("attention_mask length must match input_ids")
        if self.tokens and len(self.tokens) != size:
            raise ValueError("tokens length must match input_ids")
        if self.special_token_mask and len(self.special_token_mask) != size:
            raise ValueError("special_token_mask length must match input_ids")
        if self.padding_mask and len(self.padding_mask) != size:
            raise ValueError("padding_mask length must match input_ids")
        for spans in self.spans.values():
            for span in spans:
                if span.end > size:
                    raise ValueError("token span exceeds sequence length")
        if self.prompt_length is not None and not 0 <= self.prompt_length <= size:
            raise ValueError("prompt_length is out of bounds")
        if self.original_length is not None and self.original_length < sum(self.attention_mask):
            raise ValueError("original_length must not be smaller than attended token count")
        if self.chunk_count < 1 or not 0 <= self.chunk_index < self.chunk_count:
            raise ValueError("invalid chunk coordinates")
        if self.attention_mask and any(value not in {0, 1} for value in self.attention_mask):
            raise ValueError("attention_mask must be binary")
        if self.padding_mask and any(value not in {0, 1} for value in self.padding_mask):
            raise ValueError("padding_mask must be binary")
        if self.padding_mask and any(
            padding != 1 - attention
            for padding, attention in zip(self.padding_mask, self.attention_mask, strict=True)
        ):
            raise ValueError("padding_mask must be the inverse of attention_mask")

    @property
    def valid_positions(self) -> tuple[int, ...]:
        return tuple(index for index, value in enumerate(self.attention_mask) if value == 1)


@dataclass(frozen=True)
class PositionSelector:
    kind: Literal[
        "all",
        "first",
        "last",
        "index",
        "span",
        "subject_first",
        "subject_last",
        "question_last",
        "prompt",
        "generated",
    ]
    index: int | None = None
    span: str | None = None

    def select(self, layout: TokenLayout) -> tuple[int, ...]:
        valid = layout.valid_positions
        if not valid:
            raise ValueError("cannot select positions from an empty attended sequence")
        if self.kind == "all":
            return valid
        if self.kind == "first":
            return (valid[0],)
        if self.kind == "last":
            return (valid[-1],)
        if self.kind == "index":
            if self.index is None or self.index not in valid:
                raise ValueError("position index is missing, padded, or out of bounds")
            return (self.index,)
        role = self.span
        if self.kind.startswith("subject_"):
            role = "subject"
        elif self.kind == "question_last":
            role = "question"
        elif self.kind in {"prompt", "generated"}:
            role = self.kind
        if role is None or role not in layout.spans:
            raise ValueError(f"required token span is unavailable: {role}")
        positions = tuple(
            position
            for token_span in layout.spans[role]
            for position in range(token_span.start, token_span.end)
            if position in valid
        )
        if not positions:
            raise ValueError(f"token span contains no valid positions: {role}")
        if self.kind.endswith("_first"):
            return (positions[0],)
        if self.kind.endswith("_last"):
            return (positions[-1],)
        return positions
