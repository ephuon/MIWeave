import pytest

from reproduce.knowledge_circuits.prepare_data import append_target


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return text.split()


def test_teacher_forcing_span_contains_explicit_target_and_keeps_source():
    record = {
        "clean_sequence": "The capital of France is",
        "shuffled_sequence": "The capital of France is",
        "target_token": " Paris",
        "answer_span": [5, 6],
    }
    result = append_target(record, Tokenizer())
    assert result["clean_sequence"] == "The capital of France is Paris"
    assert result["answer_span"] == [5, 6]
    assert record["clean_sequence"] == "The capital of France is"


@pytest.mark.parametrize(
    "change",
    [
        {"target_token": ""},
        {"target_token": " New York"},
        {"shuffled_sequence": "France is"},
        {"clean_sequence": ""},
    ],
)
def test_teacher_forcing_rejects_ambiguous_or_incompatible_targets(change):
    record = {
        "clean_sequence": "The capital is",
        "shuffled_sequence": "The capital is",
        "target_token": " Paris",
        **change,
    }
    with pytest.raises(ValueError):
        append_target(record, Tokenizer())
