from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from reproduce.language_specific_neurons import prepare_data as language
from reproduce.sneuron_tst import prepare_data as sneuron


class _Tokenizer:
    eos_token_id = 9
    eos_token = "<eos>"
    pad_token_id = 9
    pad_token = "<eos>"
    padding_side = "right"
    truncation_side = "right"
    all_special_ids = [1, 9]

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        ids = [2 + ord(character) % 5 for character in text]
        return [1, *ids] if add_special_tokens else ids

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        padding: str,
        truncation: bool,
        max_length: int,
        return_attention_mask: bool,
    ) -> SimpleNamespace:
        del padding, return_attention_mask
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        ids = ids[:max_length] if truncation else ids
        mask = [1] * len(ids)
        padding_count = max_length - len(ids)
        return SimpleNamespace(
            input_ids=[*ids, *([self.pad_token_id] * padding_count)],
            attention_mask=[*mask, *([0] * padding_count)],
        )

    def get_special_tokens_mask(
        self, ids: list[int], *, already_has_special_tokens: bool
    ) -> list[int]:
        assert already_has_special_tokens
        return [int(value in self.all_special_ids) for value in ids]


def _jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_sneuron_compiler_locks_repository_1024_rows(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source.jsonl"
    _jsonl(source, [{"id": "one", "text": "abc", "style": "positive"}])
    config = {
        "environment": {
            "model": {"source": str(tmp_path / "model")},
            "tokenizer": {},
            "data": {"style_corpus": {"source": str(source)}},
        }
    }
    monkeypatch.setattr(sneuron, "_tokenizer", lambda _path: _Tokenizer())
    record = sneuron._compile_sneuron(config, output_path=tmp_path / "style-blocks.jsonl")
    rows = sneuron._read_jsonl(Path(record["path"]))
    assert len(rows[0]["input_ids"]) == 1024
    assert sum(rows[0]["attention_mask"]) == 1024
    assert sum(rows[0]["source_attention_mask"]) == 4
    assert record["valid_token_counts"] == {"positive": 1024}
    assert record["repository_counts_padding_positions"] is True
    assert config["environment"]["data"]["style_corpus"]["fields"]["input"] == "text"
    assert config["environment"]["data"]["style_corpus"]["fields"]["input_ids"] == ("input_ids")


def test_language_compiler_concatenates_identification_and_keeps_score_records(
    tmp_path: Path, monkeypatch
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"max_position_embeddings": 8}), encoding="utf-8")
    identification = tmp_path / "identification.jsonl"
    perplexity = tmp_path / "perplexity.jsonl"
    _jsonl(
        identification,
        [
            {"id": "en-1", "text": "abc", "language": "en"},
            {"id": "en-2", "text": "def", "language": "en"},
        ],
    )
    _jsonl(
        perplexity,
        [
            {"id": "en-p1", "text": "ab", "language": "en"},
            {"id": "en-p2", "text": "cd", "language": "en"},
        ],
    )
    config = {
        "environment": {
            "model": {"source": str(model)},
            "tokenizer": {},
            "data": {
                "identification_corpus": {"source": str(identification)},
                "perplexity_corpus": {"source": str(perplexity)},
            },
        }
    }
    monkeypatch.setattr(language, "_tokenizer", lambda _path: _Tokenizer())
    record = language._compile_language_neurons(
        config,
        output_paths={
            "identification_corpus": tmp_path / "identification-blocks.jsonl",
            "perplexity_corpus": tmp_path / "score-blocks.jsonl",
        },
    )
    activation_rows = language._read_jsonl(
        Path(record["datasets"]["identification_corpus"]["path"])
    )
    score_rows = language._read_jsonl(Path(record["datasets"]["perplexity_corpus"]["path"]))
    assert len(activation_rows) == 1
    assert len(activation_rows[0]["input_ids"]) == 6
    assert [row["id"] for row in score_rows] == ["en-p1", "en-p2"]
    assert all(row["attention_mask"] == [1, 1] for row in score_rows)
