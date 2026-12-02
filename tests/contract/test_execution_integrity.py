from pathlib import Path

from mi.core.executor import (
    execute,
)
from mi.core.schema import ExperimentConfig
from mi.core.validation import load_config
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.contract.test_schema import minimal_config


def test_build_direction_diagnostics_have_a_scoped_cache_version() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("build_direction")
    assert definition is not None
    assert definition.implementation_version == "common-build-direction-diagnostics-v3"


def test_fp32_scoring_fixes_have_scoped_cache_versions() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)

    expected = {
        "score_model": "common-score-model-fp32-loss-v3",
        "score_activation_replacements": (
            "expansion-activation-replacements-fp32-loss-v2"
        ),
    }
    for name, version in expected.items():
        definition = registry.get(name)
        assert definition is not None
        assert definition.implementation_version == version


def test_project_vocabulary_dtype_fix_has_a_scoped_cache_version() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)

    definition = registry.get("project_vocabulary")
    assert definition is not None
    assert (
        definition.implementation_version
        == "expansion-project-vocabulary-runtime-dtype-v2-selectors-v2"
    )


def test_contrastive_direction_capture_fix_has_a_scoped_cache_version() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)

    definition = registry.get("select_contrastive_direction")
    assert definition is not None
    assert (
        definition.implementation_version
        == "expansion-contrastive-fixed-source-math-v3"
    )


def test_second_run_uses_validated_cache_and_does_not_overwrite_manifest(
    tmp_path: Path,
) -> None:
    data = tmp_path / "items.jsonl"
    data.write_text('{"id":"one","text":"hello"}\n', encoding="utf-8")
    value = minimal_config()
    value["environment"]["model"] = {
        "backend": "transformers",
        "source": "builtin://tiny-gpt2",
        "revision": "builtin-v1",
    }
    value["environment"]["data"]["items"]["source"] = str(data)
    value["environment"]["runtime"]["cache_dir"] = str(tmp_path / "cache")
    value["environment"]["runtime"]["output_dir"] = str(tmp_path / "runs")
    config = ExperimentConfig.model_validate(value, strict=True)
    first = execute(config, config_path=tmp_path / "run.yaml")
    second = execute(config, config_path=tmp_path / "run.yaml")
    assert first.cache_hits == 0
    assert second.cache_hits == 1
    assert first.run_id != second.run_id
    assert first.manifest_path.is_file()
    assert second.manifest_path.is_file()
    assert first.manifest_path != second.manifest_path
    assert all(artifact.storage_location for artifact in second.outputs.values())


def test_derived_probe_artifacts_inherit_full_provenance(tmp_path: Path) -> None:
    path = Path(__file__).parents[1] / "golden" / "context_transformers.yaml"
    config, issues = load_config(path)
    assert not issues and config is not None
    config.environment.runtime.cache_dir = str(tmp_path / "cache")
    config.environment.runtime.output_dir = str(tmp_path / "runs")
    result = execute(config, config_path=path)
    for artifact in result.outputs.values():
        assert artifact.model_fingerprint
        assert artifact.tokenizer_fingerprint
        assert artifact.data_fingerprints
        artifact.verify_integrity()
