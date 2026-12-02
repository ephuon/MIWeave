from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from mi.operators.params import PARAM_MODELS
from mi.operators.registry import build_default_registry
from tests.helpers.documentation import LANGUAGES, heading, read_document
from tests.integration.test_operator_npu import EXECUTED_NPU_SCENARIOS
from tests.operator_audit_matrix import (
    AUDIT_MATRIX,
    HOST_OPERATORS,
    MODEL_NPU_OPERATORS,
    NPU_SCENARIOS,
)

ROOT = Path(__file__).resolve().parents[2]


def test_audit_matrix_exactly_covers_the_registered_library() -> None:
    registry = build_default_registry()
    names = set(registry.names())
    assert len(names) == 64
    assert MODEL_NPU_OPERATORS.isdisjoint(HOST_OPERATORS)
    assert MODEL_NPU_OPERATORS | HOST_OPERATORS == names
    assert set(AUDIT_MATRIX) == names


def test_device_classification_follows_required_model_operations() -> None:
    registry = build_default_registry()
    required = {
        name
        for name in registry.names()
        if registry.get(name) is not None and registry.get(name).required_operations
    }
    assert required == MODEL_NPU_OPERATORS
    assert len(MODEL_NPU_OPERATORS) == 46
    assert len(HOST_OPERATORS) == 18
    assert set(NPU_SCENARIOS) == MODEL_NPU_OPERATORS
    assert EXECUTED_NPU_SCENARIOS == frozenset(NPU_SCENARIOS.values())


@pytest.mark.parametrize("language", LANGUAGES)
def test_public_device_matrix_contains_every_operator_in_its_declared_class(language: str) -> None:
    document = read_document("docs/devices.md", language)
    model_section, host_section = document.split(
        heading(
            language, "## Operators Without Base-Model Forward Passes (18)",
            "## 无需基础模型前向的算子（18 项）",
        ), maxsplit=1,
    )
    for operator in MODEL_NPU_OPERATORS:
        assert f"`{operator}`" in model_section
    for operator in HOST_OPERATORS:
        assert f"`{operator}`" in host_section


def test_reproduce_and_golden_yaml_union_covers_every_operator() -> None:
    observed: set[str] = set()
    paths = [
        *(ROOT / "reproduce").rglob("*.yaml"),
        *(ROOT / "tests/golden").glob("*.yaml"),
    ]
    for path in paths:
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for step in value.get("steps", []):
            observed.add(step["operator"])
    assert observed == set(AUDIT_MATRIX)


@pytest.mark.parametrize("operator", sorted(AUDIT_MATRIX))
def test_every_audit_evidence_path_exists(operator: str) -> None:
    row = AUDIT_MATRIX[operator]
    for evidence in (
        row.parameter_evidence,
        row.implementation_evidence,
        row.documentation_evidence,
        row.positive_evidence,
        row.negative_evidence,
        row.state_cleanup_evidence,
        row.backend_evidence,
    ):
        assert (ROOT / evidence).is_file(), f"{operator}: missing {evidence}"


@pytest.mark.parametrize("operator", sorted(AUDIT_MATRIX))
def test_every_operator_rejects_unknown_parameters(operator: str) -> None:
    with pytest.raises(ValidationError) as captured:
        PARAM_MODELS[operator].model_validate({"__audit_unknown__": True}, strict=True)
    assert any(error["type"] == "extra_forbidden" for error in captured.value.errors())
