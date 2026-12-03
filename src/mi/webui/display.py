"""Display-only alignment. Never change the token layout used for capture."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mi.data.token_layout import TokenLayout
from mi.runtime.tokenizer import TokenizerHandle
from mi.runtime.toy import ToyTokenizer


@dataclass(frozen=True)
class TokenDisplay:
    pieces: tuple[str, ...]
    before: tuple[str, ...]
    trailing: str
    note: str


def token_display(
    text: Any, layout: TokenLayout, tokenizer: TokenizerHandle, *, add_special_tokens: bool,
) -> TokenDisplay:
    positions = layout.valid_positions
    native = tuple(
        layout.tokens[p] if layout.tokens else f"<{layout.input_ids[p]}>" for p in positions
    )
    fallback = TokenDisplay(
        native, tuple("" for _ in positions), "",
        "Reliable text alignment is unavailable; showing native token pieces. "
        "Piece boundaries do not indicate original character positions.",
    )
    if not isinstance(text, str):
        return fallback
    try:
        full_ids = tokenizer.encode(text, add_special_tokens=add_special_tokens)
        # The offline tokenizer hashes bytes. ASCII has an unambiguous one-character
        # mapping only when its special fragment syntax is absent.
        if type(tokenizer.tokenizer) is ToyTokenizer:
            if not text or not text.isascii() or "<" in text or len(full_ids) != len(text):
                return fallback
            offsets = [(i, i + 1) for i in range(len(text))]
            note = "Offline ASCII character mapping verified against actual token IDs."
        else:
            encoded = tokenizer.tokenizer(
                text, add_special_tokens=add_special_tokens, return_offsets_mapping=True,
                truncation=False, padding=False,
            )
            if list(encoded["input_ids"]) != full_ids:
                return fallback
            offsets = [(int(a), int(b)) for a, b in encoded["offset_mapping"]]
            note = (
                "Tokenizer offsets verified against actual token IDs; "
                "special tokens retain native pieces."
            )
        if len(offsets) != len(full_ids) or not positions:
            return fallback
        count = len(positions)
        start = (
            len(full_ids) - count
            if layout.truncated and tokenizer.truncation_side == "left" else 0
        )
        if start < 0 or full_ids[start:start + count] != [layout.input_ids[p] for p in positions]:
            return fallback
        if not layout.truncated and count != len(full_ids):
            return fallback
        selected = offsets[start:start + count]
        pieces, before = [], []
        cursor = selected[0][0] if start else 0
        for index, (a, b) in enumerate(selected):
            if not 0 <= a <= b <= len(text):
                return fallback
            if a == b:
                pieces.append(native[index])
                before.append("")
                continue
            # Overlapping offsets (e.g. byte pieces of one Chinese character) are
            # ambiguous. Do not duplicate characters or invent substring locations.
            if a < cursor:
                return fallback
            before.append(text[cursor:a])
            pieces.append(text[a:b])
            cursor = b
        trailing = text[cursor:] if not layout.truncated else ""
        return TokenDisplay(tuple(pieces), tuple(before), trailing, note)
    except (AttributeError, KeyError, TypeError, ValueError, NotImplementedError):
        return fallback
