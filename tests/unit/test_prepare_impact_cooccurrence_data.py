from __future__ import annotations

from reproduce.impact_of_cooccurrence.prepare_data import select_facts


class Tokenizer:
    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        if "multi" in text:
            return [1, 2]
        if text.startswith(" <") and text.endswith(">"):
            return [int(text[2:-1])]
        return [ord(char) for char in text]


def test_select_facts_round_robins_relations_in_source_order() -> None:
    records = [
        {"uid": "a1", "subj": "a", "rel_id": "P2", "output": "<1>", "truncated_input": "a"},
        {"uid": "b1", "subj": "b", "rel_id": "P1", "output": "<2>", "truncated_input": "b"},
        {"uid": "a2", "subj": "c", "rel_id": "P2", "output": "<3>", "truncated_input": "c"},
        {"uid": "b2", "subj": "d", "rel_id": "P1", "output": "<4>", "truncated_input": "d"},
    ]

    selected = select_facts(records, Tokenizer(), count=4, max_length=128)

    assert [record["uid"] for record in selected] == ["b1", "a1", "b2", "a2"]
    assert [record["source_index"] for record in selected] == [1, 0, 3, 2]


def test_select_facts_excludes_multitoken_objects() -> None:
    records = [
        {"uid": "bad", "subj": "a", "rel_id": "P1", "output": "multi", "truncated_input": "a"},
        {"uid": "good", "subj": "b", "rel_id": "P1", "output": "<2>", "truncated_input": "b"},
    ]

    selected = select_facts(records, Tokenizer(), count=1, max_length=128)

    assert [record["uid"] for record in selected] == ["good"]
