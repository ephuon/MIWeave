import hashlib
import json
from pathlib import Path

from mi.core.errors import ValidationPhase
from mi.core.paths import resolve_config_paths
from mi.core.schema import ExperimentConfig
from mi.core.validation import validate_through
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.contract.test_schema import minimal_config


def _registry():
    registry = build_default_registry()
    install_builtin_implementations(registry)
    return registry


def _sha256(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _value() -> dict:
    value = minimal_config()
    value["environment"]["model"] = {
        "backend": "transformers",
        "source": "builtin://tiny-gpt2",
        "revision": "builtin-v1",
    }
    return value


def test_declared_dataset_checksum_is_verified_and_recorded(tmp_path: Path) -> None:
    data = tmp_path / "items.jsonl"
    data.write_text('{"id":"one","text":"hello"}\n', encoding="utf-8")
    value = _value()
    value["environment"]["data"]["items"]["source"] = str(data)
    value["environment"]["data"]["items"]["checksum"] = _sha256(data)
    config = ExperimentConfig.model_validate(value, strict=True)
    assert not validate_through(
        config,
        _registry(),
        config_path=tmp_path / "run.yaml",
        through=ValidationPhase.DATASET,
    )


def test_dataset_checksum_mismatch_fails_in_dataset_phase(tmp_path: Path) -> None:
    data = tmp_path / "items.jsonl"
    data.write_text('{"id":"one","text":"hello"}\n', encoding="utf-8")
    value = _value()
    value["environment"]["data"]["items"]["source"] = str(data)
    value["environment"]["data"]["items"]["checksum"] = f"sha256:{'0' * 64}"
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "run.yaml",
        through=ValidationPhase.DATASET,
    )
    assert {issue.code for issue in issues} == {"MI-CHECKSUM-002"}
    assert {issue.phase for issue in issues} == {ValidationPhase.DATASET}


def test_asset_checksum_mismatch_fails_before_output(tmp_path: Path) -> None:
    data = tmp_path / "items.jsonl"
    data.write_text('{"id":"one","text":"hello"}\n', encoding="utf-8")
    asset = tmp_path / "templates.json"
    asset.write_text(json.dumps({"templates": ["{input}"]}), encoding="utf-8")
    value = _value()
    value["environment"]["data"]["items"]["source"] = str(data)
    value["environment"]["assets"] = {
        "templates": {
            "kind": "prompt_templates",
            "source": str(asset),
            "checksum": f"sha256:{'f' * 64}",
        }
    }
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "run.yaml",
        through=ValidationPhase.OUTPUT,
    )
    assert {issue.code for issue in issues} == {"MI-CHECKSUM-003"}


def test_checksum_placeholder_and_unknown_algorithm_fail_during_resolve(
    tmp_path: Path,
) -> None:
    data = tmp_path / "items.jsonl"
    data.write_text('{"id":"one","text":"hello"}\n', encoding="utf-8")
    for checksum in ("sha256:<replace-with-digest>", "md5:" + "0" * 32):
        value = minimal_config()
        value["environment"]["data"]["items"]["source"] = str(data)
        value["environment"]["data"]["items"]["checksum"] = checksum
        config = ExperimentConfig.model_validate(value, strict=True)
        _, issues = resolve_config_paths(
            config,
            config_path=tmp_path / "run.yaml",
            check_exists=True,
        )
        assert {issue.code for issue in issues} == {"MI-CHECKSUM-001"}
