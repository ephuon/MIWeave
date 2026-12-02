from pathlib import Path

import mi.core.validation.runtime as validation_module
from mi.core.errors import ValidationPhase
from mi.core.validation import validate_through
from tests.fixtures.validation import _config, _registry, _write_jsonl


def test_builtin_transformers_yaml_can_complete_runtime_preflight(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-gpt2"
    config.environment.model.revision = "builtin-v1"
    registry = _registry()
    issues = validate_through(
        config,
        registry,
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.OUTPUT,
    )
    assert issues == []


def test_runtime_device_failure_is_explicit(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data, device="quantum:0")
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.RUNTIME,
    )
    assert {issue.code for issue in issues} == {"MI-RUNTIME-001"}


def test_unavailable_ascend_npu_failure_is_explicit(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data, device="npu:0")
    monkeypatch.setattr(validation_module, "is_torch_npu_available", lambda: False)
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.RUNTIME,
    )
    assert {issue.code for issue in issues} == {"MI-RUNTIME-002"}
    assert "torch_npu" in issues[0].message


def test_available_ascend_npu_passes_runtime_preflight(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    cpu_runtime = validation_module.load_model_runtime(_config(data).environment)
    config = _config(data, device="npu:0")
    monkeypatch.setattr(validation_module, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(validation_module, "load_model_runtime", lambda _environment: cpu_runtime)
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.RUNTIME,
    )
    assert issues == []


def test_truncation_that_destroys_required_span_fails_before_execution(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "abcdef", "probe_span": [4, 6]}])
    config = _config(data)
    config.environment.data["items"].fields = {
        "id": "id",
        "input": "input",
        "probe_span": "probe_span",
    }
    config.environment.data["items"].tokenization.overflow.mode = "truncate"
    config.environment.tokenizer.max_length = 3
    config.steps[0].operator = "capture_activations"
    config.steps[0].params = {
        "components": ["layer.output"],
        "layers": [0],
        "tokens": {"mode": "span", "field": "probe_span", "position": "all"},
    }
    config.outputs = ["$steps.method.activations"]
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.RUNTIME,
    )
    assert {issue.code for issue in issues} == {"MI-SPAN-004"}
