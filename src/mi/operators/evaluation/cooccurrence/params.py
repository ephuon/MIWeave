from __future__ import annotations

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    NonNegativeInt,
    PositiveInt,
    StrictParams,
    _unique,
)


class MeasureFactualCooccurrenceParams(StrictParams):
    model_source: str
    model_revision: str
    tokenizer_revision: str
    expected_fact_count: PositiveInt
    expected_document_count: PositiveInt
    batch_size: PositiveInt = 8
    max_length: PositiveInt = 128
    chunk_tokens: PositiveInt = 2048
    corpus_text_field: str = "text"
    bins: list[NonNegativeInt] = Field(default_factory=lambda: [0, 10, 100, 1000, 10000, 100000])

    @model_validator(mode="after")
    def validate_protocol(self) -> MeasureFactualCooccurrenceParams:
        if not self.model_source or not self.model_revision or not self.tokenizer_revision:
            raise ValueError("model and tokenizer identities must not be empty")
        if not self.corpus_text_field:
            raise ValueError("corpus_text_field must not be empty")
        if not self.bins or self.bins != sorted(self.bins):
            raise ValueError("bins must be strictly increasing")
        _unique(self.bins, "bins")
        return self
