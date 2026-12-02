from __future__ import annotations

from typing import Any

from mi.core.artifacts import (
    Artifact,
)
from mi.core.references import EnvironmentReference, StepReference, parse_reference
from mi.core.schema import StepConfig
from mi.operators.registry import (
    OperatorDefinition,
)
from mi.runtime.context import ExecutionContext


def _resolve_runtime_reference(
    raw: str,
    context: ExecutionContext,
    step_outputs: dict[str, dict[str, Artifact]],
) -> Any:
    reference = parse_reference(raw)
    if isinstance(reference, EnvironmentReference):
        if reference.kind == "model":
            return context.model
        if reference.kind == "models":
            assert reference.name is not None
            return context.model_runtimes[reference.name].handle
        if reference.kind == "tokenizer":
            return context.tokenizer
        if reference.kind == "data":
            assert reference.name is not None
            return context.datasets[reference.name]
        assert reference.name is not None
        return context.assets[reference.name]
    assert isinstance(reference, StepReference)
    return step_outputs[reference.step_id][reference.output_port]


def _materialize_runtime_params(
    definition: OperatorDefinition,
    step: StepConfig,
    context: ExecutionContext,
) -> dict[str, Any]:
    params = definition.params_model.model_validate(step.params, strict=True).model_dump(
        mode="python", exclude_none=True
    )
    if step.operator == "train_probe" and "batch_size" not in params:
        params["batch_size"] = context.default_batch_size
    return params
