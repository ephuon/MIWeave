from pathlib import Path

import mi.core.execution.context as executor_module
import mi.core.validation.runtime as validation_module
from mi.cli import main
from mi.core.errors import MIError, ValidationPhase
from mi.core.executor import execute
from tests.fixtures.validation import _config, _write_jsonl


def test_run_preflight_failure_does_not_create_directories(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    cache = tmp_path / "cache"
    output = tmp_path / "output"
    config = _config(
        data,
        operator="dola.decode",
        params={"task": "score_candidates", "selection": "none"},
        cache_dir=cache,
        output_dir=output,
    )
    try:
        execute(config, config_path=tmp_path / "config.yaml")
    except MIError as error:
        assert {issue.phase for issue in error.issues} == {ValidationPhase.DATASET}
    else:
        raise AssertionError("invalid DoLa dataset unexpectedly executed")
    assert not cache.exists()
    assert not output.exists()


def test_run_reuses_the_runtime_loaded_by_preflight(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    calls = 0
    original = validation_module.load_model_runtime

    def counting_loader(environment):
        nonlocal calls
        calls += 1
        return original(environment)

    monkeypatch.setattr(validation_module, "load_model_runtime", counting_loader)
    monkeypatch.setattr(executor_module, "load_model_runtime", counting_loader)
    execute(config, config_path=tmp_path / "config.yaml")
    assert calls == 1


def test_cli_exposes_runtime_and_output_phases(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    path = tmp_path / "config.yaml"
    import yaml

    path.write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    assert main(["validate", str(path), "--phase", "runtime"]) == 0
    assert main(["validate", str(path), "--phase", "output"]) == 0
