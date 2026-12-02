from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact
from mi.runtime.assets import AssetResource
from mi.runtime.toy import DatasetResource


def _unwrap(value: Any) -> Any:
    return value.payload if isinstance(value, Artifact) else value


def _dataset(inputs: dict[str, Any]) -> DatasetResource:
    value = inputs["data"]
    if not isinstance(value, DatasetResource):
        raise TypeError("data input is not a DatasetResource")
    return value


def _paper_unwrap(value: Any) -> Any:
    if isinstance(value, Artifact):
        return value.payload
    if isinstance(value, AssetResource):
        return value.payload
    return value


def _payload(value: Any) -> Any:
    if isinstance(value, Artifact):
        return value.payload
    return getattr(value, "payload", value)


def _data(inputs: dict[str, Any], name: str = "data") -> DatasetResource:
    value = inputs[name]
    if not isinstance(value, DatasetResource):
        raise TypeError(f"{name} input is not a DatasetResource")
    return value


def _paper_dataset(inputs: dict[str, Any]) -> DatasetResource:
    value = inputs["data"]
    if not isinstance(value, DatasetResource):
        raise TypeError("data input is not a DatasetResource")
    return value
