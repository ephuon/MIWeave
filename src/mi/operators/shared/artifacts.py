from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact
from mi.models.handle import ModelHandle
from mi.runtime.assets import AssetResource
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.toy import DatasetResource


def _artifact(
    artifact_type: str,
    payload: Any,
    step_id: str,
    operator: str,
    *,
    ctx: ExecutionContext | None = None,
    model: ModelHandle | None = None,
    data: DatasetResource | None = None,
    cacheable: bool = True,
) -> Artifact:
    return Artifact(
        artifact_type,
        payload,
        producer_step=step_id,
        producer_operator=operator,
        model_fingerprint=model.fingerprint if model else None,
        tokenizer_fingerprint=ctx.tokenizer.fingerprint if ctx and model else None,
        data_fingerprints=[data.fingerprint] if data else [],
        cacheable=cacheable,
    )


def _paper_artifact(
    artifact_type: str,
    payload: Any,
    step_id: str,
    operator: str,
    *,
    runtime: ModelRuntime | None = None,
    data: DatasetResource | None = None,
    assets: list[Any] | None = None,
    tokenizer: bool = True,
    coordinate_fingerprint: str | None = None,
) -> Artifact:
    return Artifact(
        artifact_type,
        payload,
        producer_step=step_id,
        producer_operator=operator,
        model_fingerprint=runtime.handle.fingerprint if runtime else None,
        tokenizer_fingerprint=(
            runtime.tokenizer.fingerprint if runtime is not None and tokenizer else None
        ),
        data_fingerprints=[data.fingerprint] if data else [],
        asset_fingerprints=[
            value.fingerprint for value in (assets or []) if isinstance(value, AssetResource)
        ],
        coordinate_fingerprint=coordinate_fingerprint,
    )


def _expansion_artifact(
    kind: str,
    payload: Any,
    step_id: str,
    operator: str,
    *,
    ctx: ExecutionContext | None = None,
    model: ModelHandle | None = None,
    data: DatasetResource | None = None,
    cacheable: bool = True,
) -> Artifact:
    return _artifact(
        kind,
        payload,
        step_id,
        operator,
        ctx=ctx,
        model=model,
        data=data,
        cacheable=cacheable,
    )


def _asset_values(value: Any) -> list[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]
