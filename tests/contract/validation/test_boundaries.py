from copy import deepcopy
from types import SimpleNamespace

import pytest
import yaml

import mi.core.validation.lifecycle as lifecycle
import mi.core.validation.output as output
import mi.core.validation.runtime as runtime
from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.validation import load_config, preflight, static_validate
from tests.fixtures.validation import _config, _registry, _write_jsonl


@pytest.mark.parametrize("content", [None, "environment: [", "- not-a-config"])
def test_parse_failure_preserves_path_and_creates_no_output(tmp_path, content):
    path = tmp_path / "invalid.yaml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    config, issues = load_config(path)
    assert config is None
    assert len(issues) == 1
    issue = issues[0]
    assert issue.code == ("MI-SCHEMA-001" if content == "- not-a-config" else "MI-PARSE-001")
    assert issue.phase == ValidationPhase.PARSE
    assert issue.config_path == str(path)
    assert issue.step_id is None and issue.operator is None and issue.record_id is None
    assert issue.severity == "error"
    assert issue.message
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "output").exists()


def test_unknown_yaml_field_reports_exact_location_and_value(tmp_path):
    value = _config(tmp_path / "data.jsonl").model_dump(mode="json")
    value["environment"]["model"]["unknown"] = "unexpected"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    config, issues = load_config(path)
    assert config is None
    assert [issue.to_dict() for issue in issues] == [
        {
            "code": "MI-SCHEMA-001",
            "phase": "parse",
            "message": "Extra inputs are not permitted",
            "config_path": str(path),
            "field_path": "environment.model.unknown",
            "step_id": None,
            "operator": None,
            "record_id": None,
            "expected": None,
            "observed": "unexpected",
            "severity": "error",
        }
    ]


def test_static_parameter_issue_preserves_all_context_without_mutating_config(tmp_path):
    config = _config(tmp_path / "data.jsonl")
    config.steps[0].params["unknown"] = 123
    before = config.model_dump(mode="json")
    path = tmp_path / "config.yaml"
    issues = static_validate(config, _registry(), config_path=path)
    assert [issue.to_dict() for issue in issues] == [
        {
            "code": "MI-PARAM-001",
            "phase": "static",
            "message": "Extra inputs are not permitted",
            "config_path": str(path),
            "field_path": "steps.method.params.unknown",
            "step_id": "method",
            "operator": "generate_text",
            "record_id": None,
            "expected": None,
            "observed": 123,
            "severity": "error",
        }
    ]
    assert config.model_dump(mode="json") == before


def test_dataset_issue_preserves_record_and_step_context_and_stops_runtime(tmp_path, monkeypatch):
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "bad-record", "input": "prompt", "candidates": []}])
    config = _config(
        data, operator="dola.decode", params={"task": "score_candidates", "selection": "none"}
    )
    config.environment.data["items"].fields["candidates"] = "candidates"
    before = config.model_dump(mode="json")

    def unexpected(*args, **kwargs):
        raise AssertionError("runtime must not start after a dataset error")

    monkeypatch.setattr(lifecycle, "runtime_validate", unexpected)
    path = tmp_path / "config.yaml"
    result = preflight(config, _registry(), config_path=path, through=ValidationPhase.OUTPUT)
    assert [issue.to_dict() for issue in result.issues] == [
        {
            "code": "MI-DATA-023",
            "phase": "dataset",
            "message": "DoLa candidate scoring requires a non-empty string candidate list",
            "config_path": str(path),
            "field_path": None,
            "step_id": "method",
            "operator": "dola.decode",
            "record_id": "bad-record",
            "expected": None,
            "observed": [],
            "severity": "error",
        }
    ]
    assert result.datasets is not None and result.datasets["items"][0]["id"] == "bad-record"
    assert result.resolved is not None
    assert result.resolved["_resolved_paths"]["environment.data.items.source"][
        "content_digest"
    ].startswith("sha256:")
    assert result.model_runtime is None and result.model_runtimes is None
    assert config.model_dump(mode="json") == before
    assert not (tmp_path / "cache").exists() and not (tmp_path / "output").exists()


@pytest.mark.parametrize("through", list(ValidationPhase))
@pytest.mark.parametrize("fail", [False, True], ids=["success", "early-error"])
def test_cumulative_phase_order_and_returned_state(tmp_path, monkeypatch, through, fail):
    config = _config(tmp_path / "data.jsonl")
    before = config.model_dump(mode="json")
    resolved = deepcopy(before)
    resolved["_resolved_paths"] = {"sentinel": {"source": "retained"}}
    datasets = {"items": [{"id": "one", "input": "prompt"}]}
    model_runtime = object()
    named = {"reference": object()}
    phases = list(ValidationPhase)
    stop = phases.index(through)
    # Request OUTPUT on errors to prove no later phase can run.
    requested = ValidationPhase.OUTPUT if fail and stop else through
    issue = ValidationIssue("MI-TEST-001", through, "phase error", config_path="sentinel")
    calls = []

    def stage(phase, value=None):
        def check(*args, **kwargs):
            calls.append(phase)
            errors = [issue] if fail and phase == through else []
            if phase == ValidationPhase.RESOLVE:
                assert kwargs["check_exists"] is True
                assert args[0] is config
                return resolved, errors
            if phase == ValidationPhase.DATASET:
                assert args[1] is resolved
                return datasets, errors
            if phase == ValidationPhase.RUNTIME:
                assert args[0] is not config
                assert args[0].model_dump(mode="json") == before
                assert args[1] is datasets
                assert kwargs["resolved"] is resolved
                return errors, model_runtime, named
            if phase == ValidationPhase.OUTPUT:
                assert args[0] is resolved
            return errors

        return check

    for phase, name in zip(
        phases[1:],
        [
            "static_validate",
            "resolve_config_paths",
            "capability_validate",
            "dataset_validate",
            "runtime_validate",
            "output_validate",
        ],
        strict=True,
    ):
        monkeypatch.setattr(lifecycle, name, stage(phase))
    result = preflight(config, _registry(), config_path=tmp_path / "config.yaml", through=requested)
    assert calls == phases[1 : stop + 1]
    assert result.issues == ([issue] if fail and stop else [])
    if fail and stop:
        assert result.issues[0] is issue
    assert result.resolved is (resolved if stop >= 2 else None)
    assert result.datasets is (datasets if stop >= 4 else None)
    assert result.model_runtime is (model_runtime if stop >= 5 else None)
    assert result.model_runtimes is (named if stop >= 5 else None)
    assert config.model_dump(mode="json") == before
    assert "_resolved_paths" in resolved
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("kind", ["file", "denied"])
def test_output_errors_preserve_location_and_do_not_create_directories(tmp_path, monkeypatch, kind):
    blocked = tmp_path / "blocked"
    if kind == "file":
        blocked.write_text("keep", encoding="utf-8")
    else:
        blocked = blocked / "nested"
        checked = []

        def denied(path, mode):
            checked.append((path, mode))
            return False

        monkeypatch.setattr(output.os, "access", denied)
    resolved = {"environment": {"runtime": {"cache_dir": str(blocked), "output_dir": str(blocked)}}}
    before = deepcopy(resolved)
    path = tmp_path / "config.yaml"
    issues = output.output_validate(resolved, config_path=path)
    assert len(issues) == 2
    assert [i.field_path for i in issues] == [
        "environment.runtime.cache_dir",
        "environment.runtime.output_dir",
    ]
    assert all(i.code == ("MI-OUTPUT-005" if kind == "file" else "MI-OUTPUT-006") for i in issues)
    assert all(i.phase == ValidationPhase.OUTPUT and i.config_path == str(path) for i in issues)
    assert all(i.observed == str(blocked) for i in issues)
    if kind == "file":
        assert all(i.expected == "directory path" for i in issues)
        assert blocked.read_text(encoding="utf-8") == "keep"
    else:
        assert checked == [(tmp_path, output.os.W_OK)] * 2
        assert not blocked.parent.exists()
    assert resolved == before


@pytest.mark.parametrize("failure", ["primary", "named", "fingerprint"])
def test_runtime_loading_failure_returns_no_partial_runtime(tmp_path, monkeypatch, failure):
    config = _config(tmp_path / "data.jsonl")
    config.environment.models["reference"] = config.environment.model.model_copy(deep=True)
    before = config.model_dump(mode="json")
    primary = SimpleNamespace(tokenizer=SimpleNamespace(fingerprint="shared"))
    calls = []

    def load(environment):
        calls.append(environment)
        if failure == "primary" or (failure == "named" and len(calls) == 2):
            raise ValueError("initialization sentinel")
        if failure == "fingerprint" and len(calls) == 2:
            return SimpleNamespace(tokenizer=SimpleNamespace(fingerprint="different"))
        return primary

    monkeypatch.setattr(runtime, "load_model_runtime", load)
    issues, model, models = runtime.runtime_validate(
        config, {}, config_path=tmp_path / "config.yaml"
    )
    assert model is None and models == {}
    assert len(issues) == 1
    assert issues[0].code == "MI-RUNTIME-003"
    assert issues[0].phase == ValidationPhase.RUNTIME
    assert issues[0].field_path == "environment.model"
    assert issues[0].config_path == str(tmp_path / "config.yaml")
    assert (
        "shared tokenizer fingerprint" if failure == "fingerprint" else "initialization sentinel"
    ) in issues[0].message
    assert len(calls) == (1 if failure == "primary" else 2)
    assert config.model_dump(mode="json") == before
    assert not (tmp_path / "cache").exists()


def test_runtime_layout_failure_keeps_loaded_runtime_in_result(tmp_path, monkeypatch):
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    model = runtime.load_model_runtime(config.environment)
    monkeypatch.setattr(runtime, "load_model_runtime", lambda _: model)

    def fail(*args, **kwargs):
        raise ValueError("layout sentinel")

    monkeypatch.setattr(runtime, "materialize_dataset_layouts", fail)
    result = preflight(
        config, _registry(), config_path=tmp_path / "config.yaml", through=ValidationPhase.OUTPUT
    )
    assert result.model_runtime is model
    assert result.model_runtimes == {}
    assert result.datasets is not None and result.datasets["items"][0]["id"] == "one"
    assert result.resolved is not None
    assert [i.code for i in result.issues] == ["MI-RUNTIME-004"]
    assert result.issues[0].field_path == "environment.tokenizer"
    assert "layout sentinel" in result.issues[0].message
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "output").exists()
