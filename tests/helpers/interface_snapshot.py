"""Location-independent public interface capture for the stage-two migration."""

from __future__ import annotations

import ast
import inspect
import textwrap
from dataclasses import asdict, is_dataclass
from enum import Enum
from importlib import import_module
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mi.core.schema import ExperimentConfig
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


def normalize(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if is_dataclass(value) and not isinstance(value, type):
        return normalize(asdict(value))
    if isinstance(value, dict):
        return {str(key): normalize(item) for key, item in value.items()}
    if isinstance(value, set | frozenset):
        return sorted(normalize(item) for item in value)
    if isinstance(value, tuple | list):
        return [normalize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str | bool | int | float):
        return value
    return repr(value)


def capture_interfaces() -> dict[str, Any]:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    operators = {}
    for name in registry.names():
        definition = registry.get(name)
        assert definition is not None
        model = definition.params_model
        fields = {
            key: {
                "required": info.is_required(),
                "default": (
                    None
                    if info.is_required()
                    else normalize(info.get_default(call_default_factory=True))
                ),
                "alias": normalize(info.alias),
                "validation_alias": normalize(info.validation_alias),
                "serialization_alias": normalize(info.serialization_alias),
            }
            for key, info in model.model_fields.items()
        }
        validators = {
            kind: {
                key: normalize(value.info)
                for key, value in getattr(model.__pydantic_decorators__, kind).items()
            }
            for kind in ("validators", "field_validators", "root_validators", "model_validators")
        }
        operators[name] = {
            "inputs": normalize(definition.inputs),
            "outputs": normalize(definition.outputs),
            "allowed_params": sorted(definition.allowed_params),
            "required_params": sorted(definition.required_params),
            "parameter_fields": fields,
            "params_model_config": normalize(model.model_config),
            "params_schema": model.model_json_schema(by_alias=False, mode="validation"),
            "params_alias_schema": model.model_json_schema(by_alias=True, mode="validation"),
            "validator_declarations": validators,
            "schema_available": definition.schema_available,
            "implementation_available": definition.implementation_available,
            "implementation_version": definition.implementation_version,
            "supported_backends": sorted(definition.supported_backends),
            "required_operations": sorted(item.value for item in definition.required_operations),
            "allows_multiple_models": definition.allows_multiple_models,
            "parallel_strategy": normalize(definition.parallel_strategy),
            "parallel_version": definition.parallel_version,
        }
    return {
        "snapshot_format": "mi-refactor-interface-baseline/v1",
        "operators": operators,
        "core_schema": ExperimentConfig.model_json_schema(by_alias=False, mode="validation"),
    }


def capture_parameter_rules() -> dict[str, str]:
    """Keep validator bodies (including nested models) and helpers beyond JSON Schema.

    Public parameter classes remain compatibility exports; private helpers are read
    from their authoritative modules using the original snapshot keys.
    ASTs ignore source locations and formatting, but retain decorators and expressions.
    """
    from mi.operators import params

    rules = {}
    for name, value in vars(params).items():
        if inspect.isclass(value) and issubclass(value, BaseModel):
            for kind in ("validators", "field_validators", "root_validators", "model_validators"):
                for key, validator in getattr(value.__pydantic_decorators__, kind).items():
                    source = textwrap.dedent(inspect.getsource(validator.func))
                    rules[f"{name}.{key}"] = ast.dump(ast.parse(source))
        elif inspect.isfunction(value) and value.__module__.startswith("mi.operators"):
            rules[name] = ast.dump(ast.parse(textwrap.dedent(inspect.getsource(value))))
    helper_owners = {
        "_trace_components": [
            "mi.operators.attribution.causal_tracing.params",
            "_trace_components",
        ],
        "_merge_optimization_compat": [
            "mi.operators.editing._params",
            "_merge_optimization_compat",
        ],
        "_quality_metrics": [
            "mi.operators.evaluation.evaluate_generation_quality.params",
            "_quality_metrics",
        ],
        "_target_metrics": ["mi.operators.evaluation.score_targets.params", "_target_metrics"],
        "_probe_controls": ["mi.operators.probing.train_probe.params", "_probe_controls"],
        "_finite": ["mi.operators.shared.params", "_finite"],
        "_unique": ["mi.operators.shared.params", "_unique"],
        "_score_metrics": ["mi.operators.shared.params", "_score_metrics"],
    }
    for name, (module, symbol) in helper_owners.items():
        value = getattr(import_module(module), symbol)
        rules[name] = ast.dump(ast.parse(textwrap.dedent(inspect.getsource(value))))
    return rules
