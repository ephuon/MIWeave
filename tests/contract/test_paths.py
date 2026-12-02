from pathlib import Path

from mi.core.paths import resolve_config_paths, resolve_path
from mi.core.schema import ExperimentConfig
from tests.contract.test_schema import minimal_config


def test_relative_path_is_yaml_relative_not_cwd(tmp_path: Path, monkeypatch) -> None:
    config_dir = tmp_path / "experiment"
    config_dir.mkdir()
    config = config_dir / "run.yaml"
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    resolved = resolve_path("./data/items.jsonl", config_path=config)
    assert resolved.absolute == (config_dir / "data/items.jsonl").resolve()


def test_bare_dataset_asset_cache_and_output_paths_are_yaml_relative(
    tmp_path: Path, monkeypatch
) -> None:
    config_dir = tmp_path / "experiment"
    data_dir = config_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "items.jsonl").write_text('{"id":"one","input":"hello"}\n', encoding="utf-8")
    (data_dir / "templates.json").write_text('{"templates":["{input}"]}', encoding="utf-8")
    value = minimal_config()
    value["environment"]["data"]["items"]["source"] = "data/items.jsonl"
    value["environment"]["assets"] = {
        "templates": {
            "kind": "prompt_templates",
            "source": "data/templates.json",
        }
    }
    value["environment"]["runtime"]["cache_dir"] = "state/cache"
    value["environment"]["runtime"]["output_dir"] = "state/output"
    config = ExperimentConfig.model_validate(value, strict=True)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    resolved, issues = resolve_config_paths(
        config,
        config_path=config_dir / "run.yaml",
        check_exists=True,
    )
    assert not issues
    assert resolved["environment"]["data"]["items"]["source"] == str(
        (data_dir / "items.jsonl").resolve()
    )
    assert resolved["environment"]["assets"]["templates"]["source"] == str(
        (data_dir / "templates.json").resolve()
    )
    assert resolved["environment"]["runtime"]["cache_dir"] == str(
        (config_dir / "state/cache").resolve()
    )
    assert resolved["environment"]["runtime"]["output_dir"] == str(
        (config_dir / "state/output").resolve()
    )
    assert not (config_dir / "state").exists()


def test_existing_bare_model_path_is_local_but_provider_id_remains_remote(
    tmp_path: Path,
) -> None:
    local = tmp_path / "models" / "tiny"
    local.mkdir(parents=True)
    value = minimal_config()
    value["environment"]["model"] = {
        "backend": "transformers",
        "source": "models/tiny",
    }
    config = ExperimentConfig.model_validate(value, strict=True)
    resolved, issues = resolve_config_paths(
        config, config_path=tmp_path / "run.yaml", check_exists=True
    )
    assert "MI-REV-002" not in {issue.code for issue in issues}
    assert resolved["environment"]["model"]["source"] == str(local.resolve())


def test_named_model_paths_are_yaml_relative(tmp_path: Path) -> None:
    local = tmp_path / "models" / "guide"
    local.mkdir(parents=True)
    value = minimal_config()
    value["environment"]["models"] = {
        "guide": {"backend": "transformers", "source": "models/guide"}
    }
    config = ExperimentConfig.model_validate(value, strict=True)
    resolved, issues = resolve_config_paths(
        config, config_path=tmp_path / "run.yaml", check_exists=True
    )
    assert "MI-REV-002" not in {issue.code for issue in issues}
    assert resolved["environment"]["models"]["guide"]["source"] == str(local.resolve())


def test_parent_segments_are_normalized(tmp_path: Path) -> None:
    config = tmp_path / "nested" / "run.yaml"
    assert (
        resolve_path("../data.json", config_path=config).absolute
        == (tmp_path / "data.json").resolve()
    )


def test_remote_model_requires_fixed_revision(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    data.write_text('{"input": "hello"}\n', encoding="utf-8")
    value = minimal_config()
    value["environment"]["model"] = {
        "backend": "transformers",
        "source": "organization/model",
    }
    value["environment"]["data"]["items"]["source"] = str(data)
    config = ExperimentConfig.model_validate(value, strict=True)
    _, issues = resolve_config_paths(
        config,
        config_path=tmp_path / "config.yaml",
        check_exists=True,
    )
    assert "MI-REV-002" in {issue.code for issue in issues}


def test_dataset_revision_placeholder_is_rejected(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    data.write_text('{"input": "hello"}\n', encoding="utf-8")
    value = minimal_config()
    value["environment"]["data"]["items"]["source"] = str(data)
    value["environment"]["data"]["items"]["revision"] = "<replace-with-revision>"
    config = ExperimentConfig.model_validate(value, strict=True)
    _, issues = resolve_config_paths(
        config,
        config_path=tmp_path / "config.yaml",
        check_exists=True,
    )
    assert "MI-REV-001" in {issue.code for issue in issues}
