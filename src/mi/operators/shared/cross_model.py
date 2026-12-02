from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact
from mi.models.handle import ModelHandle
from mi.operators.shared.capture import _record_layout
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.toy import DatasetResource


def _handle(value: Any, name: str) -> ModelHandle:
    if isinstance(value, Artifact):
        value = value.payload
    if not isinstance(value, ModelHandle):
        raise TypeError(f"{name} input is not a ModelHandle")
    return value


def _dataset(inputs: dict[str, Any]) -> DatasetResource:
    value = inputs["data"]
    if not isinstance(value, DatasetResource):
        raise TypeError("data input is not a DatasetResource")
    return value


def _runtimes(
    ctx: ExecutionContext, inputs: dict[str, Any], explicit_name: str
) -> tuple[ModelRuntime, ModelRuntime]:
    target = ctx.runtime_for_model(_handle(inputs.get("model", ctx.model), "model"))
    other = ctx.runtime_for_model(_handle(inputs[explicit_name], explicit_name))
    if target.handle.fingerprint == other.handle.fingerprint:
        raise ValueError("cross-model operators require two distinct model fingerprints")
    if target.tokenizer.fingerprint != other.tokenizer.fingerprint:
        raise ValueError("cross-model operators require identical tokenizer fingerprints")
    if target.handle.identity.architecture != other.handle.identity.architecture:
        raise ValueError("cross-model operators require the same model architecture")
    if target.num_layers != other.num_layers:
        raise ValueError("cross-model operators require the same layer count")
    return target, other


def _layers(runtime: ModelRuntime, value: Any) -> list[int]:
    layers = list(range(runtime.num_layers)) if value == "all" else [int(x) for x in value]
    if not layers or layers != sorted(set(layers)):
        raise ValueError("layers must be non-empty, unique, and increasing")
    if any(layer < 0 or layer >= runtime.num_layers for layer in layers):
        raise ValueError("layer is out of range")
    return layers


def _valid_prompt_ids(data: DatasetResource, record: dict[str, Any]) -> list[int]:
    layout = _record_layout(data, record)
    ids = [
        token
        for token, attended in zip(layout.input_ids, layout.attention_mask, strict=True)
        if attended
    ]
    if not ids:
        raise ValueError("cross-model operators require non-empty prompts")
    return ids


def _artifact(
    artifact_type: str,
    payload: Any,
    step_id: str,
    operator: str,
    *,
    target: ModelRuntime,
    data: DatasetResource,
) -> Artifact:
    return Artifact(
        artifact_type,
        payload,
        producer_step=step_id,
        producer_operator=operator,
        model_fingerprint=target.handle.fingerprint,
        tokenizer_fingerprint=target.tokenizer.fingerprint,
        data_fingerprints=[data.fingerprint],
    )
