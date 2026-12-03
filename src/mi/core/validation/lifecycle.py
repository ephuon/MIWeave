from __future__ import annotations

from pathlib import Path

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.paths import resolve_config_paths
from mi.core.schema import ExperimentConfig
from mi.operators.registry import OperatorRegistry

from .capability import capability_validate
from .dataset import dataset_validate
from .output import output_validate
from .runtime import runtime_validate
from .static import static_validate
from .types import PreflightResult

_PHASE_ORDER = {
    ValidationPhase.PARSE: 0,
    ValidationPhase.STATIC: 1,
    ValidationPhase.RESOLVE: 2,
    ValidationPhase.CAPABILITY: 3,
    ValidationPhase.DATASET: 4,
    ValidationPhase.RUNTIME: 5,
    ValidationPhase.OUTPUT: 6,
}


def preflight(
    config: ExperimentConfig,
    registry: OperatorRegistry,
    *,
    config_path: Path,
    through: ValidationPhase,
) -> PreflightResult:
    if through is ValidationPhase.PARSE:
        return PreflightResult([])
    issues = static_validate(config, registry, config_path=config_path)
    if issues or _PHASE_ORDER[through] <= _PHASE_ORDER[ValidationPhase.STATIC]:
        return PreflightResult(issues)

    resolved, issues = resolve_config_paths(config, config_path=config_path, check_exists=True)
    if issues or _PHASE_ORDER[through] <= _PHASE_ORDER[ValidationPhase.RESOLVE]:
        return PreflightResult(issues, resolved=resolved)

    resolved_value = dict(resolved)
    resolved_value.pop("_resolved_paths", None)
    resolved_config = ExperimentConfig.model_validate(resolved_value, strict=True)
    issues = capability_validate(resolved_config, registry, config_path=config_path)
    if issues or _PHASE_ORDER[through] <= _PHASE_ORDER[ValidationPhase.CAPABILITY]:
        return PreflightResult(issues, resolved=resolved)

    datasets, issues = dataset_validate(config, resolved, config_path=config_path)
    if issues or _PHASE_ORDER[through] <= _PHASE_ORDER[ValidationPhase.DATASET]:
        return PreflightResult(issues, resolved=resolved, datasets=datasets)

    issues, model_runtime, model_runtimes = runtime_validate(
        resolved_config,
        datasets,
        config_path=config_path,
        resolved=resolved,
    )
    if issues or _PHASE_ORDER[through] <= _PHASE_ORDER[ValidationPhase.RUNTIME]:
        return PreflightResult(
            issues,
            resolved=resolved,
            datasets=datasets,
            model_runtime=model_runtime,
            model_runtimes=model_runtimes,
        )

    return PreflightResult(
        output_validate(resolved, config_path=config_path),
        resolved=resolved,
        datasets=datasets,
        model_runtime=model_runtime,
        model_runtimes=model_runtimes,
    )


def validate_through(
    config: ExperimentConfig,
    registry: OperatorRegistry,
    *,
    config_path: Path,
    through: ValidationPhase,
) -> list[ValidationIssue]:
    return preflight(
        config,
        registry,
        config_path=config_path,
        through=through,
    ).issues
