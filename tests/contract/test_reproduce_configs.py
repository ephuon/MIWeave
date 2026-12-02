from pathlib import Path

import pytest

from mi.core.validation import load_config, static_validate
from mi.operators.registry import build_default_registry

CONFIGS = sorted((Path(__file__).parents[2] / "reproduce").rglob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_all_reproduction_configs_are_statically_valid(path: Path) -> None:
    config, parse_issues = load_config(path)
    assert not parse_issues
    assert config is not None
    assert static_validate(config, build_default_registry(), config_path=path) == []


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_canonical_reproduction_configs_are_accelerator_portable(path: Path) -> None:
    config, parse_issues = load_config(path)
    assert not parse_issues
    assert config is not None
    assert config.environment.runtime.device == "auto"
