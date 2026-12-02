from pathlib import Path

from mi.core.errors import ValidationPhase
from mi.core.validation import validate_through
from tests.fixtures.validation import _config, _registry, _write_jsonl


def test_dataset_errors_are_reported_before_runtime(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "duplicate", "input": "a"}, {"id": "duplicate", "input": "b"}])
    config = _config(data)
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.RUNTIME,
    )
    assert "MI-DATA-006" in {issue.code for issue in issues}
    assert {issue.phase for issue in issues} == {ValidationPhase.DATASET}
