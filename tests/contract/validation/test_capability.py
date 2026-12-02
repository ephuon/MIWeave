from pathlib import Path

import mi.core.validation.capability as validation_module
from mi.core.errors import ValidationPhase
from mi.core.validation import validate_through
from mi.models.adapters.transformers import transformers_capabilities
from mi.runtime.loading import RuntimeModelMetadata
from tests.fixtures.validation import _config, _registry, _write_jsonl


def test_newly_implemented_operator_passes_capability_phase(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(
        data,
        operator="dola.decode",
        params={"task": "score_candidates", "selection": "none"},
    )
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert issues == []


def test_dola_generation_requires_kv_cache_during_capability(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(
        data,
        operator="dola.decode",
        params={
            "task": "generate",
            "selection": "none",
            "generation": {"max_new_tokens": 1},
        },
    )
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert {issue.code for issue in issues} == {"MI-CAP-007"}


def test_common_operator_supports_transformers_backend(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-gpt2"
    config.environment.model.revision = "builtin-v1"
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert issues == []


def test_llama_attention_probabilities_pass_capability(
    tmp_path: Path, monkeypatch
) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(
        data,
        operator="capture_attention_maps",
        params={"layers": [0], "quantity": "probabilities", "head_reduction": "mean"},
    )
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-gpt2"
    config.environment.model.revision = "builtin-v1"
    monkeypatch.setattr(
        validation_module,
        "inspect_model_environment",
        lambda _environment: RuntimeModelMetadata(
            family="llama",
            num_layers=2,
            capabilities=transformers_capabilities("llama"),
        ),
    )
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert issues == []


def test_llama_attention_logits_pass_capability_before_forward(
    tmp_path: Path, monkeypatch
) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(
        data,
        operator="capture_attention_maps",
        params={"layers": [0], "quantity": "logits", "head_reduction": "mean"},
    )
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-gpt2"
    config.environment.model.revision = "builtin-v1"
    monkeypatch.setattr(
        validation_module,
        "inspect_model_environment",
        lambda _environment: RuntimeModelMetadata(
            family="llama",
            num_layers=2,
            capabilities=transformers_capabilities("llama"),
        ),
    )
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert issues == []


def test_bert_rejects_causal_generation_during_capability(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-bert"
    config.environment.model.revision = "builtin-v1"
    issues = validate_through(
        config,
        _registry(),
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert {issue.code for issue in issues} == {"MI-CAP-006"}


def test_transformers_layer_bounds_fail_in_capability_phase(tmp_path: Path) -> None:
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    config.environment.model.backend = "transformers"
    config.environment.model.source = "builtin://tiny-gpt2"
    config.environment.model.revision = "builtin-v1"
    config.steps[0].operator = "capture_activations"
    config.steps[0].params = {
        "components": ["layer.output"],
        "layers": [5],
        "token_selector": {"position": "last"},
    }
    config.outputs = ["$steps.method.activations"]
    registry = _registry()
    definition = registry.get("capture_activations")
    assert definition is not None
    definition.supported_backends = frozenset({"toy", "transformers"})
    issues = validate_through(
        config,
        registry,
        config_path=tmp_path / "config.yaml",
        through=ValidationPhase.CAPABILITY,
    )
    assert {issue.code for issue in issues} == {"MI-CAP-003"}
