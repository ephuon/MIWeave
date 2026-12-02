import json
from pathlib import Path

from mi.core.errors import ValidationPhase
from mi.core.validation import load_config, validate_through
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry

GOLDEN = Path(__file__).parents[1] / "golden"


def _registry():
    registry = build_default_registry()
    install_builtin_implementations(registry)
    return registry


def _load(name: str):
    path = GOLDEN / name
    config, issues = load_config(path)
    assert not issues and config is not None
    return path, config


def _jsonl(path: Path, records: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )


def test_rome_duplicate_subject_fails_in_dataset_phase(tmp_path: Path) -> None:
    config_path, config = _load("rome_transformers.yaml")
    edits = tmp_path / "edits.jsonl"
    _jsonl(
        edits,
        [
            {
                "id": "edit",
                "prompt": "Alice met Alice",
                "subject": "Alice",
                "target": "<5>",
            }
        ],
    )
    config.environment.data["edit"].source = str(edits)
    issues = validate_through(
        config,
        _registry(),
        config_path=config_path,
        through=ValidationPhase.DATASET,
    )
    assert {issue.code for issue in issues} == {"MI-DATA-021"}


def test_rome_continuation_boundary_fails_in_runtime_phase(tmp_path: Path) -> None:
    config_path, config = _load("rome_transformers.yaml")
    edits = tmp_path / "edits.jsonl"
    _jsonl(
        edits,
        [
            {
                "id": "edit",
                "prompt": "Alice lives in",
                "subject": "Alice",
                "target": "",
            }
        ],
    )
    config.environment.data["edit"].source = str(edits)
    issues = validate_through(
        config,
        _registry(),
        config_path=config_path,
        through=ValidationPhase.RUNTIME,
    )
    assert {issue.code for issue in issues} == {"MI-RUNTIME-012"}


def test_knowledge_neurons_mask_and_target_fail_before_execution(
    tmp_path: Path,
) -> None:
    config_path, config = _load("knowledge_neurons.yaml")
    records = tmp_path / "kn.jsonl"
    _jsonl(
        records,
        [
            {
                "id": "bad",
                "prompt": "No mask here",
                "target": "two tokens",
                "fact": "f",
                "relation": "r",
            }
        ],
    )
    config.environment.data["prompts"].source = str(records)
    issues = validate_through(
        config,
        _registry(),
        config_path=config_path,
        through=ValidationPhase.RUNTIME,
    )
    assert {issue.code for issue in issues} == {"MI-RUNTIME-010", "MI-RUNTIME-011"}


def test_acdc_pair_alignment_and_metric_range_fail_in_runtime(
    tmp_path: Path,
) -> None:
    config_path, config = _load("acdc_transformer_lens.yaml")
    pairs = tmp_path / "pairs.jsonl"
    _jsonl(pairs, [{"id": "bad", "clean": "x", "corrupted": "much longer"}])
    config.environment.data["pairs"].source = str(pairs)
    config.steps[0].params["metric_tokens"] = 99
    issues = validate_through(
        config,
        _registry(),
        config_path=config_path,
        through=ValidationPhase.RUNTIME,
    )
    assert {issue.code for issue in issues} == {"MI-RUNTIME-016", "MI-RUNTIME-017"}


def test_dola_rejects_masked_lm_in_capability_phase() -> None:
    config_path, config = _load("dola.yaml")
    config.environment.model.source = "builtin://tiny-bert"
    issues = validate_through(
        config,
        _registry(),
        config_path=config_path,
        through=ValidationPhase.CAPABILITY,
    )
    assert {issue.code for issue in issues} == {"MI-CAP-006"}
