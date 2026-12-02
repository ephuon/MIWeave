from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact
from mi.models.bundles import save_derived_model_bundle
from mi.models.handle import ModelHandle
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.runtime.context import ExecutionContext


def _model(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelHandle:
    return shared_runtime._model(ctx, inputs)


def _derived_model_artifact(
    ctx: ExecutionContext,
    handle: ModelHandle,
    step_id: str,
    operator: str,
    *,
    kind: str,
    provenance: dict[str, Any],
) -> Artifact:
    location = save_derived_model_bundle(
        ctx.output_dir / "derived-models",
        handle,
        kind=kind,
        provenance=provenance,
    )
    artifact = _artifact(
        "ModelHandle",
        handle,
        step_id,
        operator,
        model=handle,
        cacheable=False,
    )
    artifact.storage_location = str(location)
    return artifact
