from pathlib import Path

from mi.core.errors import ValidationPhase
from mi.core.validation import validate_through
from tests.fixtures.validation import _config, _registry


def test_requested_phase_is_cumulative(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    config = _config(missing)
    assert (
        validate_through(
            config,
            _registry(),
            config_path=tmp_path / "config.yaml",
            through=ValidationPhase.STATIC,
        )
        == []
    )
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.RESOLVE,
    )
    assert {issue.phase for issue in issues} == {ValidationPhase.RESOLVE}
