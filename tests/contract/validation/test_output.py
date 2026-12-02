from pathlib import Path

from mi.core.errors import ValidationPhase
from mi.core.validation import validate_through
from tests.fixtures.validation import _config, _registry, _write_jsonl


def test_output_validation_does_not_create_directories(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    cache = tmp_path / "not-created" / "cache"
    output = tmp_path / "not-created" / "output"
    config = _config(data, cache_dir=cache, output_dir=output)
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.OUTPUT,
    )
    assert issues == []
    assert not cache.exists()
    assert not output.exists()
