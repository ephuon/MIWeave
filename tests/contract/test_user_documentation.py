from __future__ import annotations

import importlib
import json
import math
import re
import shutil
from pathlib import Path

import pytest
import yaml

from mi.cli import main
from mi.core.errors import ValidationPhase
from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.core.validation import static_validate, validate_through
from mi.data.loading import SUPPORTED_LOADERS
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.helpers.documentation import LANGUAGES, heading, read_document

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/quickstart"


def test_required_transformer_lens_backend_can_import() -> None:
    backend = importlib.import_module("transformer_lens")
    assert backend.HookedTransformer is not None


@pytest.mark.parametrize("language", LANGUAGES)
def test_operator_index_uses_every_registered_yaml_name(language: str) -> None:
    document = read_document("docs/operators/README.md", language)
    entries = re.findall(r"^- \[([^\]]+)\]\(([^)]+)\)", document, re.MULTILINE)
    assert len(entries) == len({name for name, _ in entries})
    assert {name for name, _ in entries} == set(build_default_registry().names())
    assert all((ROOT / "docs/operators" / target).is_file() for _, target in entries)


@pytest.mark.parametrize("language", LANGUAGES)
def test_configuration_reference_contains_the_actual_runnable_example(language: str) -> None:
    document = read_document("docs/core_ir.md", language)
    start = heading(language, "## Minimal Runnable Configuration", "## 最小可运行配置")
    end = heading(language, "## Top-Level Fields", "## 顶层字段")
    section = document.split(start, maxsplit=1)[1].split(end)[0]
    match = re.search(r"```yaml\n(.*?)```", section, re.DOTALL)
    assert match is not None
    raw = yaml.safe_load(match.group(1))
    assert raw == yaml.safe_load((EXAMPLE / "experiment.yaml").read_text())
    config = ExperimentConfig.model_validate(raw, strict=True)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    assert not static_validate(config, registry, config_path=EXAMPLE / "experiment.yaml")


@pytest.mark.parametrize("language", LANGUAGES)
def test_documented_dataset_loaders_match_runtime_support(language: str) -> None:
    document = read_document("docs/core_ir.md", language)
    start = heading(language, "## Data", "## 数据")
    end = heading(language, "## Common Runtime Settings", "## 常用运行设置")
    section = document.split(start, maxsplit=1)[1].split(end)[0]
    row = next(line for line in section.splitlines() if line.startswith("| `loader` |"))
    assert set(re.findall(r"`([^`]+)`", row)) - {"loader"} == SUPPORTED_LOADERS


def test_quickstart_uses_only_its_own_data_and_persists_a_report(tmp_path: Path) -> None:
    directory = tmp_path / "quickstart"
    shutil.copytree(EXAMPLE, directory, ignore=shutil.ignore_patterns("runs", ".mi_cache"))
    path = directory / "experiment.yaml"
    config = ExperimentConfig.model_validate(yaml.safe_load(path.read_text()), strict=True)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    assert not validate_through(config, registry, config_path=path, through=ValidationPhase.OUTPUT)
    assert not (directory / "runs").exists()
    assert not (directory / ".mi_cache").exists()
    result = execute(config, config_path=path)
    assert result.cache_hits == 0
    artifact = result.outputs["$steps.information.metrics"]
    assert artifact.artifact_type == "MetricTable"
    assert artifact.payload["count"] == 2
    assert math.isfinite(artifact.payload["v_information"])
    assert result.manifest_path.parent.is_relative_to(directory / "runs")
    report = result.manifest_path.parent / "outputs/000.json"
    saved = json.loads(report.read_text())
    assert saved["artifact_type"] == "MetricTable"
    assert saved["payload"] == artifact.payload
    assert len(json.loads(result.manifest_path.read_text())["steps"]) == 3


def test_inspect_displays_missing_resource_paths_but_resolve_validation_rejects_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / "experiment.yaml"
    shutil.copyfile(EXAMPLE / "experiment.yaml", path)
    missing = tmp_path / "data/prompts.jsonl"
    assert not missing.exists()
    assert main(["inspect", str(path), "--resolved"]) == 0
    resolved = json.loads(capsys.readouterr().out)
    assert Path(resolved["environment"]["data"]["prompts"]["source"]) == missing
    assert main(["validate", str(path), "--phase", "resolve"]) == 3
    issues = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert any(issue["code"] == "MI-PATH-001" and issue["phase"] == "resolve" for issue in issues)
    assert not missing.exists()
    assert not (tmp_path / ".mi_cache").exists()
    assert not (tmp_path / "runs").exists()


def _marked_code(document: str, marker: str, language: str) -> list[str]:
    return re.findall(
        rf"<!-- {re.escape(marker)} -->\n```{language}\n(.*?)```",
        document,
        re.DOTALL,
    )


@pytest.mark.parametrize("language", LANGUAGES)
def test_experiment_guide_assembles_the_runnable_quickstart(language: str) -> None:
    document = read_document("docs/usage.md", language)
    raw = yaml.safe_load(_marked_code(document, "guide-environment", "yaml")[0])
    assert raw["steps"] == []  # Explicitly marked as an unfinished skeleton.
    for block in _marked_code(document, "guide-step", "yaml"):
        raw["steps"].extend(yaml.safe_load(block))
    actual = ExperimentConfig.model_validate(raw, strict=True)
    expected = ExperimentConfig.model_validate(
        yaml.safe_load((EXAMPLE / "experiment.yaml").read_text()), strict=True
    )
    # Omitting the inherited tokenizer is the only deliberate surface difference.
    assert actual.model_dump() == expected.model_dump()
    assert not static_validate(
        actual, build_default_registry(), config_path=EXAMPLE / "experiment.yaml"
    )


@pytest.mark.parametrize("language", LANGUAGES)
def test_documented_budget_function_preserves_exact_ids_and_contexts(language: str) -> None:
    document = read_document("docs/resources.md", language)
    namespace: dict = {}
    exec(compile(_marked_code(document, "token-budget-function", "python")[0],
                 "documented_token_budget", "exec"), namespace)

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return [int(value) for value in text.split()]

        def decode(self, ids):
            return " ".join(map(str, ids))

    make_records = namespace["budget_records"]
    tokenizer = Tokenizer()
    documents = ["1 2 3 4 5", "6 7 8 9"]
    largest = make_records(documents, tokenizer, 9, max_length=4)
    for budget in range(1, 10):
        rows = make_records(documents, tokenizer, budget, max_length=4)
        assert sum(sum(row["attention_mask"]) for row in rows) == budget
        assert [token for row in rows for token in row["input_ids"]] == list(range(1, budget + 1))
        for small, large in zip(rows, largest, strict=False):
            assert small["id"] == large["id"]
            assert small["input_ids"] == large["input_ids"][:len(small["input_ids"])]
        assert all(0 < len(row["input_ids"]) <= 4 for row in rows)
    for budget in (0, -1, 10):
        with pytest.raises(ValueError):
            make_records(documents, tokenizer, budget, max_length=4)
