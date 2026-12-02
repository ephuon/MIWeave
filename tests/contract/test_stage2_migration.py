from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from mi.operators import builtin, params
from mi.operators.registry import build_default_registry
from mi.operators.shared import params as shared_params
from tests.conftest import pytest_collection_modifyitems
from tests.helpers.expansion_coverage import (
    REQUIRED_GUARDS,
    expansion_case_names,
    expansion_test_functions,
)
from tests.helpers.interface_snapshot import capture_interfaces, capture_parameter_rules

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/refactor_stage2"
BASELINE = json.loads((FIXTURES / "interfaces.json").read_text(encoding="utf-8"))
EXTENSION = json.loads((ROOT / "tests/fixtures/interface_repairs.json").read_text())
EXPECTED_OPERATORS = {
    **BASELINE["operators"],
    **{
        name: {**BASELINE["operators"].get(name, {}), **delta}
        for name, delta in EXTENSION["operators"].items()
    },
}
DOMAIN_REPAIRS = json.loads((ROOT / "tests/fixtures/l3_data_contract_interfaces.json").read_text())
for _name, _delta in DOMAIN_REPAIRS["operators"].items():
    EXPECTED_OPERATORS[_name] = {**EXPECTED_OPERATORS[_name], **_delta}
PRECISION_REPAIRS = json.loads(
    (ROOT / "tests/fixtures/attention_precision_interfaces.json").read_text()
)
for _name, _delta in PRECISION_REPAIRS["operators"].items():
    EXPECTED_OPERATORS[_name] = {**EXPECTED_OPERATORS[_name], **_delta}


@pytest.fixture(scope="module")
def current_interfaces() -> dict:
    return capture_interfaces()


@pytest.mark.parametrize("operator", sorted(EXPECTED_OPERATORS))
def test_operator_interface_matches_stage2_baseline(
    operator: str, current_interfaces: dict
) -> None:
    assert current_interfaces["operators"][operator] == EXPECTED_OPERATORS[operator]


def test_core_schema_and_operator_inventory_match_stage2_baseline(current_interfaces: dict) -> None:
    assert current_interfaces["core_schema"] == BASELINE["core_schema"]
    assert len(BASELINE["operators"]) == 62
    assert set(current_interfaces["operators"]) == set(EXPECTED_OPERATORS)
    assert set(builtin.IMPLEMENTATIONS) == set(builtin.IMPLEMENTATION_VERSIONS)
    assert set(params.PARAM_MODELS) == set(EXPECTED_OPERATORS)


def test_custom_parameter_rules_match_stage2_baseline() -> None:
    expected = json.loads((FIXTURES / "parameter_rules.json").read_text(encoding="utf-8"))
    assert capture_parameter_rules() == {**expected, **EXTENSION["parameter_rules"]}


def test_implementation_versions_survive_module_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    def moved(*args, **kwargs):
        raise AssertionError("version installation must not execute an operator")

    moved.__module__ = "mi.operators.evaluation.future_location.operator"
    for name in builtin.IMPLEMENTATIONS:
        monkeypatch.setitem(builtin.IMPLEMENTATIONS, name, moved)
    registry = build_default_registry()
    builtin.install_builtin_implementations(registry)
    for name in registry.names():
        definition = registry.get(name)
        assert definition is not None
        assert definition.implementation is moved
        assert (
            definition.implementation_version == EXPECTED_OPERATORS[name]["implementation_version"]
        )


def test_missing_explicit_version_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(builtin.IMPLEMENTATION_VERSIONS, "evaluate_generations")
    with pytest.raises(KeyError, match="evaluate_generations"):
        builtin.install_builtin_implementations(build_default_registry())


def test_shared_parameters_are_same_compatibility_objects() -> None:
    for name in (
        "StrictParams",
        "EmptyParams",
        "NonNegativeInt",
        "PositiveInt",
        "NonNegativeFloat",
        "PositiveFloat",
        "UnitFloat",
        "OpenUnitFloat",
        "GroupValue",
        "LayerList",
        "LayerSelection",
    ):
        assert getattr(params, name) is getattr(shared_params, name)
    from mi.operators.evaluation.evaluate_generation_quality import params as quality_params

    assert quality_params._unique is shared_params._unique
    from mi.operators.selection.select_units import params as selection_params

    assert selection_params._finite is shared_params._finite
    assert params.EmptyParams().model_dump() == {}
    assert all(
        issubclass(model, shared_params.StrictParams) for model in params.PARAM_MODELS.values()
    )


@pytest.mark.parametrize("value", [{"unknown": 1}, {"count": "1"}, {"score": float("nan")}])
def test_shared_parameters_preserve_strict_rejection(value: dict) -> None:
    class ExampleParams(shared_params.StrictParams):
        count: int = 1
        score: float = 1.0

    with pytest.raises(ValidationError):
        ExampleParams.model_validate(value)


@pytest.mark.parametrize(
    "modules",
    [
        (
            "mi.operators.shared.params",
            "mi.operators.params",
            "mi.operators.registry",
            "mi.operators.builtin",
        ),
        (
            "mi.operators.builtin",
            "mi.operators.registry",
            "mi.operators.params",
            "mi.operators.shared.params",
        ),
    ],
)
def test_parameter_compatibility_import_orders(modules: tuple[str, ...]) -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); import importlib; "
        f"[importlib.import_module(name) for name in {modules!r}]; "
        "from mi.operators import params; from mi.operators.shared.params import StrictParams; "
        "assert params.StrictParams is StrictParams; "
        "assert all(issubclass(model, StrictParams) for model in params.PARAM_MODELS.values())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_expansion_evidence_resolves_old_and_nested_new_locations(tmp_path: Path) -> None:
    (tmp_path / "test_expansion_stateless.py").write_text(
        "def test_old(): pass\n", encoding="utf-8"
    )
    nested = tmp_path / "unit/operators/evaluation"
    nested.mkdir(parents=True)
    (nested / "test_moved.py").write_text("def test_moved(): pass\n", encoding="utf-8")
    expected = frozenset({"test_old", "test_moved"})
    assert set(expansion_test_functions(tmp_path, expected)) == expected


def test_expansion_evidence_rejects_missing_test(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="missing expansion tests: test_missing"):
        expansion_test_functions(tmp_path, frozenset({"test_missing"}))


def test_expansion_evidence_rejects_duplicate_test(tmp_path: Path) -> None:
    for filename in ("test_old.py", "test_new.py"):
        (tmp_path / filename).write_text("def test_duplicate(): pass\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="duplicate expansion test test_duplicate"):
        expansion_test_functions(tmp_path, frozenset({"test_duplicate"}))


def _collection_items(names: set[str]) -> list:
    # Collection protection must work with migrated paths, before execution/deselection.
    config = SimpleNamespace(getoption=lambda option: False)
    return [
        SimpleNamespace(
            name=name,
            path=Path("tests/unit/operators/test_moved.py"),
            config=config,
            get_closest_marker=lambda marker: None,
        )
        for name in sorted(names)
    ]


def test_expansion_collection_requires_guards_after_moves() -> None:
    names = set(expansion_case_names())
    assert names
    with pytest.raises(pytest.UsageError, match="omitted coverage guards"):
        pytest_collection_modifyitems(_collection_items(names))
    pytest_collection_modifyitems(_collection_items(names | REQUIRED_GUARDS))


def test_partial_expansion_collection_remains_allowed() -> None:
    name = sorted(expansion_case_names())[0]
    pytest_collection_modifyitems(_collection_items({name}))
