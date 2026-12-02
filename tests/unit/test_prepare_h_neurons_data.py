from __future__ import annotations

import json
from pathlib import Path

import pytest

from reproduce.h_neurons import prepare_data as prepare


def test_rows_accepts_upstream_multiline_json_strings(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    path.write_text(
        '{"a":{"response":"line 1\\nline 2","question":"q","answer_tokens":["x"]}}\n'
        '{"b":{"response":"ok","question":"q2","answer_tokens":["y"]}}\n',
        encoding="utf-8",
    )
    assert list(prepare.rows(path)) == ["a", "b"]


def test_write_jsonl_is_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "prepared.jsonl"
    prepare.write_jsonl(path, [{"b": 2, "a": 1}])
    assert path.read_text(encoding="utf-8") == '{"a":1,"b":2}\n'


def test_rows_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    row = json.dumps({"a": {"response": "x"}})
    path.write_text(f"{row}\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        prepare.rows(path)
