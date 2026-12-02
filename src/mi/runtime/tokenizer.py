from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

from mi.data.token_layout import TokenLayout, TokenSpan


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class TokenizerIdentity:
    source: str
    revision: str
    backend: str
    vocabulary_digest: str
    config_digest: str

    @property
    def fingerprint(self) -> str:
        return _digest(asdict(self))


@dataclass
class TokenizerHandle:
    identity: TokenizerIdentity
    tokenizer: Any
    padding_side: Literal["left", "right"] = "right"
    truncation_side: Literal["left", "right"] = "right"

    @property
    def fingerprint(self) -> str:
        return self.identity.fingerprint

    @property
    def vocab_size(self) -> int:
        value = getattr(self.tokenizer, "vocab_size", None)
        if isinstance(value, int):
            return value
        vocabulary = self.tokenizer.get_vocab()
        return len(vocabulary)

    @property
    def pad_token_id(self) -> int:
        value = getattr(self.tokenizer, "pad_token_id", None)
        return int(value) if value is not None else 0

    @property
    def eos_token_id(self) -> int | None:
        value = getattr(self.tokenizer, "eos_token_id", None)
        return int(value) if value is not None else None

    @property
    def mask_token_id(self) -> int | None:
        value = getattr(self.tokenizer, "mask_token_id", None)
        return int(value) if value is not None else None

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        try:
            encoded = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except TypeError:
            encoded = self.tokenizer.encode(text)
        return [int(value) for value in encoded]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        try:
            return str(
                self.tokenizer.decode(
                    ids,
                    skip_special_tokens=skip_special_tokens,
                )
            )
        except TypeError:
            return str(self.tokenizer.decode(ids))

    def layout(
        self,
        text: str,
        *,
        subject: str | None = None,
        question: str | None = None,
    ) -> TokenLayout:
        native = getattr(self.tokenizer, "layout", None)
        if callable(native):
            return native(text, subject=subject, question=question)
        requested_spans = (("subject", subject), ("question", question))
        if not any(needle for _, needle in requested_spans):
            return self.materialize(text, add_special_tokens=True)[0]
        raw_ids, offsets = self._full_text_offsets(text)
        logical_spans: dict[str, list[tuple[int, int]]] = {}
        for role, needle in requested_spans:
            if not needle:
                continue
            start_char = text.find(needle)
            if start_char < 0:
                continue
            end_char = start_char + len(needle)
            positions = [
                index
                for index, (start, end) in enumerate(offsets)
                if start < end_char and end > start_char
            ]
            if not positions:
                raise ValueError(
                    f"tokenizer offset mapping does not cover the {role} character span"
                )
            first, last = positions[0], positions[-1]
            if positions != list(range(first, last + 1)):
                raise ValueError(f"tokenizer offset mapping for {role} is not contiguous")
            logical_spans[role] = [(first, last + 1)]
        if raw_ids != self.encode(text, add_special_tokens=False):
            raise ValueError("tokenizer offset mapping IDs do not match full-text encoding")
        return self.materialize(
            text,
            logical_spans=logical_spans,
            add_special_tokens=True,
        )[0]

    def _full_text_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        try:
            encoded = self.tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
        except (NotImplementedError, TypeError, ValueError) as error:
            raise ValueError(
                "tokenizer must provide full-text offset mappings for logical spans"
            ) from error
        getter = getattr(encoded, "get", None)
        if not callable(getter):
            raise ValueError("tokenizer offset mapping result must be a mapping")
        raw_ids_value = getter("input_ids")
        offsets_value = getter("offset_mapping")
        if raw_ids_value is None or offsets_value is None:
            raise ValueError("tokenizer did not return full-text offset mappings")
        raw_ids = [int(value) for value in raw_ids_value]
        try:
            offsets = [(int(value[0]), int(value[1])) for value in offsets_value]
        except (IndexError, TypeError, ValueError) as error:
            raise ValueError("tokenizer returned invalid full-text offset mappings") from error
        if len(raw_ids) != len(offsets):
            raise ValueError("tokenizer offset mapping length does not match input IDs")
        if any(start < 0 or end < start or end > len(text) for start, end in offsets):
            raise ValueError("tokenizer returned out-of-range full-text offsets")
        return raw_ids, offsets

    def _tokens(self, ids: list[int]) -> tuple[str, ...]:
        converter = getattr(self.tokenizer, "convert_ids_to_tokens", None)
        if callable(converter):
            values = converter(ids)
            if isinstance(values, list):
                return tuple(str(value) for value in values)
        return tuple(f"<{value}>" for value in ids)

    def materialize(
        self,
        text: str,
        *,
        logical_spans: dict[str, list[tuple[int, int]]] | None = None,
        member: str | None = None,
        generated_text: str | None = None,
        add_special_tokens: bool = True,
        max_length: int | None = None,
        padding: Literal["none", "max_length"] = "none",
        overflow_mode: Literal["error", "truncate", "chunk"] = "error",
        overlap_tokens: int = 0,
        sequence_role: Literal["prefill", "combined", "decode"] | None = None,
    ) -> tuple[TokenLayout, ...]:
        raw_prompt = self.encode(text, add_special_tokens=False)
        prompt_ids = self.encode(text, add_special_tokens=add_special_tokens)
        prompt_offset = _subsequence_offset(prompt_ids, raw_prompt)
        generated_ids = (
            self.encode(generated_text, add_special_tokens=False)
            if generated_text is not None
            else []
        )
        ids = [*prompt_ids, *generated_ids]
        spans: dict[str, list[tuple[int, int]]] = {
            "prompt": [(prompt_offset, prompt_offset + len(raw_prompt))]
        }
        if generated_ids:
            spans["generated"] = [(len(prompt_ids), len(ids))]
        for role, role_spans in (logical_spans or {}).items():
            spans[role] = [
                (prompt_offset + int(start), prompt_offset + int(end)) for start, end in role_spans
            ]
        for role, role_spans in spans.items():
            for start, end in role_spans:
                if start < 0 or end <= start or end > len(ids):
                    raise ValueError(f"invalid logical span for {role}: [{start}, {end})")

        if max_length is None or len(ids) <= max_length:
            windows = [(0, len(ids))]
        elif overflow_mode == "error":
            raise ValueError(f"tokenized input length {len(ids)} exceeds max_length {max_length}")
        elif overflow_mode == "truncate":
            if self.truncation_side == "right":
                windows = [(0, max_length)]
            else:
                windows = [(len(ids) - max_length, len(ids))]
        else:
            if overlap_tokens >= max_length:
                raise ValueError("chunk overlap_tokens must be smaller than max_length")
            stride = max_length - overlap_tokens
            windows = []
            start = 0
            while start < len(ids):
                end = min(start + max_length, len(ids))
                windows.append((start, end))
                if end == len(ids):
                    break
                start += stride

        required_roles = set(logical_spans or {})
        for role in required_roles:
            for required in spans[role]:
                if not any(start <= required[0] and required[1] <= end for start, end in windows):
                    raise ValueError(f"overflow destroys required span {role}: {required}")

        result: list[TokenLayout] = []
        role = sequence_role or ("combined" if generated_ids else "prefill")
        for chunk_index, (window_start, window_end) in enumerate(windows):
            chunk_ids = ids[window_start:window_end]
            chunk_spans: dict[str, tuple[TokenSpan, ...]] = {}
            for span_role, role_spans in spans.items():
                adjusted: list[TokenSpan] = []
                for start, end in role_spans:
                    clipped_start = max(start, window_start)
                    clipped_end = min(end, window_end)
                    if clipped_start < clipped_end:
                        adjusted.append(
                            TokenSpan(
                                clipped_start - window_start,
                                clipped_end - window_start,
                                span_role,
                            )
                        )
                if adjusted:
                    chunk_spans[span_role] = tuple(adjusted)

            left_padding = 0
            right_padding = 0
            if padding == "max_length":
                if max_length is None:
                    raise ValueError("padding=max_length requires max_length")
                padding_count = max_length - len(chunk_ids)
                if self.padding_side == "left":
                    left_padding = padding_count
                else:
                    right_padding = padding_count
            if left_padding:
                chunk_ids = [self.pad_token_id] * left_padding + chunk_ids
                chunk_spans = {
                    span_role: tuple(
                        TokenSpan(
                            item.start + left_padding,
                            item.end + left_padding,
                            item.role,
                        )
                        for item in role_spans
                    )
                    for span_role, role_spans in chunk_spans.items()
                }
            if right_padding:
                chunk_ids = chunk_ids + [self.pad_token_id] * right_padding
            attention = [0] * left_padding + [1] * (window_end - window_start) + [0] * right_padding
            regular_ranges = [
                (prompt_offset, prompt_offset + len(raw_prompt)),
                *(([(len(prompt_ids), len(ids))]) if generated_ids else []),
            ]
            special_mask = (
                [1] * left_padding
                + [
                    0 if any(start <= index < end for start, end in regular_ranges) else 1
                    for index in range(window_start, window_end)
                ]
                + [1] * right_padding
            )
            prompt_boundary = left_padding + max(
                0,
                min(len(prompt_ids), window_end) - window_start,
            )
            result.append(
                TokenLayout(
                    input_ids=tuple(chunk_ids),
                    attention_mask=tuple(attention),
                    tokens=self._tokens(chunk_ids),
                    spans=chunk_spans,
                    special_token_mask=tuple(special_mask),
                    padding_mask=tuple(1 - value for value in attention),
                    prompt_length=prompt_boundary,
                    member=member,
                    sequence_role=role,
                    original_length=len(ids),
                    truncated=len(ids) > window_end - window_start,
                    chunk_index=chunk_index,
                    chunk_count=len(windows),
                )
            )
        return tuple(result)


def _subsequence_offset(sequence: list[int], subsequence: list[int]) -> int:
    if not subsequence:
        return 0
    limit = len(sequence) - len(subsequence) + 1
    for start in range(max(limit, 0)):
        if sequence[start : start + len(subsequence)] == subsequence:
            return start
    raise ValueError("tokenizer special-token layout does not preserve the raw input tokens")


def tokenizer_handle(
    tokenizer: Any,
    *,
    source: str,
    revision: str,
    backend: str,
    padding_side: Literal["left", "right"],
    truncation_side: Literal["left", "right"],
) -> TokenizerHandle:
    vocabulary_getter = getattr(tokenizer, "get_vocab", None)
    vocabulary = (
        vocabulary_getter()
        if callable(vocabulary_getter)
        else {"vocab_size": getattr(tokenizer, "vocab_size", None)}
    )
    config = {
        "class": type(tokenizer).__name__,
        "padding_side": padding_side,
        "truncation_side": truncation_side,
        "special_tokens": getattr(tokenizer, "special_tokens_map", {}),
    }
    return TokenizerHandle(
        identity=TokenizerIdentity(
            source=source,
            revision=revision,
            backend=backend,
            vocabulary_digest=_digest(vocabulary),
            config_digest=_digest(config),
        ),
        tokenizer=tokenizer,
        padding_side=padding_side,
        truncation_side=truncation_side,
    )
