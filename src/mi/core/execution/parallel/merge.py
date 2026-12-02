from __future__ import annotations

from typing import Any

from mi.core.artifacts import (
    Artifact,
)
from mi.runtime.context import ExecutionContext
from mi.runtime.distributed import (
    ParallelExecution,
    partition_dataset,
)
from mi.runtime.toy import DatasetResource


def _artifact_payload(outputs: dict[str, Artifact]) -> dict[str, dict[str, Any]]:
    return {port: artifact.to_dict() for port, artifact in outputs.items()}


def _artifacts_from_payload(payload: dict[str, Any]) -> dict[str, Artifact]:
    return {port: Artifact.from_dict(value) for port, value in payload.items()}


def _record_order(context: ExecutionContext) -> dict[str, int]:
    result: dict[str, int] = {}
    for dataset in context.datasets.values():
        for record in dataset.records:
            key = str(record["id"])
            if key not in result:
                result[key] = len(result)
    return result


def _sort_record_rows(value: list[Any], order: dict[str, int]) -> list[Any]:
    if not value or not all(isinstance(item, dict) for item in value):
        return value
    fields = ("record_id", "id")
    field = next((name for name in fields if all(name in item for item in value)), None)
    if field is None:
        return value
    return sorted(
        value,
        key=lambda item: (order.get(str(item[field]), len(order)), str(item[field])),
    )


def _merge_values(values: list[Any], *, field_name: str, order: dict[str, int]) -> Any:
    first = values[0]
    if all(value == first for value in values[1:]):
        return first
    if all(isinstance(value, list) for value in values):
        merged = [item for value in values for item in value]
        return _sort_record_rows(merged, order)
    if all(isinstance(value, dict) for value in values):
        keys = set(first)
        if any(set(value) != keys for value in values[1:]):
            raise ValueError(f"distributed partials disagree on keys for {field_name}")
        return {
            key: _merge_values(
                [value[key] for value in values], field_name=f"{field_name}.{key}", order=order
            )
            for key in sorted(keys)
        }
    if field_name.rsplit(".", 1)[-1] in {"count", "total", "num_records"} and all(
        isinstance(value, int | float) for value in values
    ):
        return sum(values)
    raise ValueError(f"distributed partials cannot be merged for field {field_name}")


def _merge_partial_artifacts(
    partials: list[dict[str, Artifact]],
    *,
    context: ExecutionContext,
) -> dict[str, Artifact]:
    if not partials:
        raise ValueError("all data-parallel ranks received an empty dataset shard")
    ports = set(partials[0])
    if any(set(partial) != ports for partial in partials[1:]):
        raise ValueError("data-parallel ranks produced different output ports")
    order = _record_order(context)
    merged: dict[str, Artifact] = {}
    for port in sorted(ports):
        artifacts = [partial[port] for partial in partials]
        first = artifacts[0]
        if any(
            artifact.artifact_type != first.artifact_type
            or artifact.producer_step != first.producer_step
            or artifact.producer_operator != first.producer_operator
            for artifact in artifacts[1:]
        ):
            raise ValueError(f"data-parallel artifact metadata differs for output {port}")
        merged[port] = Artifact(
            artifact_type=first.artifact_type,
            payload=_merge_values(
                [artifact.payload for artifact in artifacts], field_name=port, order=order
            ),
            producer_step=first.producer_step,
            producer_operator=first.producer_operator,
            schema_version=first.schema_version,
            cacheable=first.cacheable,
        )
    return merged


def _shard_inputs(
    inputs: dict[str, Any], parallel: ParallelExecution
) -> tuple[dict[str, Any], bool]:
    sharded: dict[str, Any] = {}
    dataset_sizes: list[int] = []
    for port, value in inputs.items():
        if isinstance(value, DatasetResource):
            value = partition_dataset(value, rank=parallel.rank, world_size=parallel.world_size)
            dataset_sizes.append(len(value.records))
        elif isinstance(value, list):
            replaced = []
            for item in value:
                if isinstance(item, DatasetResource):
                    item = partition_dataset(
                        item, rank=parallel.rank, world_size=parallel.world_size
                    )
                    dataset_sizes.append(len(item.records))
                replaced.append(item)
            value = replaced
        sharded[port] = value
    return sharded, bool(dataset_sizes) and all(size > 0 for size in dataset_sizes)
