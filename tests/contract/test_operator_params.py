from copy import deepcopy
from pathlib import Path

import pytest
from pydantic import ValidationError

from mi.core.schema import ExperimentConfig
from mi.core.validation import load_config, static_validate
from mi.operators.builtin import install_builtin_implementations
from mi.operators.params import PARAM_MODELS
from mi.operators.registry import build_default_registry
from tests.contract.test_schema import minimal_config


def _issues_for(params: dict) -> set[str]:
    value = minimal_config()
    value["steps"][0]["params"] = params
    config = ExperimentConfig.model_validate(value, strict=True)
    return {issue.code for issue in static_validate(config, build_default_registry())}


def test_every_registered_operator_has_a_strict_params_model() -> None:
    registry = build_default_registry()
    assert len(registry.names()) == 64
    assert set(registry.names()) == set(PARAM_MODELS)
    for name in registry.names():
        definition = registry.get(name)
        assert definition is not None
        assert definition.params_model.model_config["extra"] == "forbid"
        assert definition.params_model.model_config["strict"] is True
        assert definition.allowed_params == frozenset(definition.params_model.model_fields)


def test_every_registered_operator_has_a_runtime_implementation() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    unavailable = [
        name for name in registry.names() if not registry.get(name).implementation_available
    ]
    assert unavailable == []


def test_parameter_values_are_strictly_typed() -> None:
    assert "MI-PARAM-003" in _issues_for({"max_new_tokens": "10"})


def test_parameter_cross_constraints_are_checked() -> None:
    assert "MI-PARAM-003" in _issues_for({"strategy": "greedy", "max_new_tokens": 1, "top_p": 0.5})


def test_missing_required_operator_parameter_is_reported() -> None:
    value = minimal_config()
    value["steps"][0] = {
        "id": "direction",
        "operator": "build_direction",
        "inputs": {"data": "$env.data.items"},
        "params": {"positive_member": "positive", "layer": 0},
    }
    value["outputs"] = ["$steps.direction.direction"]
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = static_validate(config, build_default_registry())
    assert "MI-PARAM-002" in {issue.code for issue in issues}


def test_nested_unknown_parameter_is_reported() -> None:
    value = minimal_config()
    value["steps"][0] = {
        "id": "discover",
        "operator": "acdc.discover_circuit",
        "inputs": {"data": "$env.data.items"},
        "params": {
            "clean_member": "clean",
            "corrupted_member": "corrupted",
            "threshold": 0.1,
            "graph": {"features": "component", "mystery": True},
        },
    }
    value["outputs"] = ["$steps.discover.circuit"]
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = static_validate(config, build_default_registry())
    assert "MI-PARAM-001" in {issue.code for issue in issues}


@pytest.mark.parametrize(
    "path",
    sorted(
        [
            *(Path(__file__).parents[2] / "reproduce").rglob("*.yaml"),
            *(Path(__file__).parents[1] / "golden").glob("*.yaml"),
        ]
    ),
    ids=lambda path: path.name,
)
def test_existing_yaml_params_remain_compatible(path: Path) -> None:
    config, parse_issues = load_config(path)
    assert not parse_issues
    assert config is not None
    issues = static_validate(config, build_default_registry(), config_path=path)
    assert not [issue for issue in issues if issue.code.startswith("MI-PARAM")]


def test_compatibility_aliases_must_not_conflict() -> None:
    value = deepcopy(minimal_config())
    value["steps"][0]["params"] = {
        "strategy": "greedy",
        "decoding": "sample",
        "max_new_tokens": 1,
    }
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = static_validate(config, build_default_registry())
    assert "MI-PARAM-003" in {issue.code for issue in issues}


@pytest.mark.parametrize("operator", ["rome.compute_update", "memit.compute_updates"])
def test_nested_optimization_aliases_materialize_canonical_values(operator: str) -> None:
    required = (
        {"layer": 1}
        if operator == "rome.compute_update"
        else {
            "layers": [1, 2],
            "moment_weight": 10.0,
        }
    )
    parsed = PARAM_MODELS[operator].model_validate(
        {
            **required,
            "optimization": {
                "steps": 7,
                "learning_rate": 0.25,
                "weight_decay": 0.1,
            },
        },
        strict=True,
    )
    values = parsed.model_dump(mode="python", exclude_none=True)
    assert values["optimization_steps"] == 7
    assert values["learning_rate"] == 0.25
    assert values["weight_decay"] == 0.1


def test_nested_and_flat_optimization_aliases_must_agree() -> None:
    with pytest.raises(ValidationError, match="disagree"):
        PARAM_MODELS["rome.compute_update"].model_validate(
            {
                "layer": 1,
                "learning_rate": 0.5,
                "optimization": {"learning_rate": 0.25},
            },
            strict=True,
        )


@pytest.mark.parametrize("solver", ["stable_solve", "repository_inverse"])
def test_rome_preconditioning_solver_is_explicit(solver: str) -> None:
    parsed = PARAM_MODELS["rome.compute_update"].model_validate(
        {"layer": 1, "preconditioning_solver": solver}, strict=True
    )
    assert parsed.preconditioning_solver == solver


def test_rome_preconditioning_solver_rejects_unknown_value() -> None:
    with pytest.raises(ValidationError, match="preconditioning_solver"):
        PARAM_MODELS["rome.compute_update"].model_validate(
            {"layer": 1, "preconditioning_solver": "auto"}, strict=True
        )
