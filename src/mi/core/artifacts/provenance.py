from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .types import Artifact, ArtifactProvenance


def _one_or_none(values: set[str], name: str, *, allow_multiple: bool) -> str | None:
    if len(values) > 1 and not allow_multiple:
        raise ValueError(f"inputs contain incompatible {name} fingerprints")
    if len(values) > 1:
        return None
    return sorted(values)[0] if values else None


def merge_provenance(
    values: Iterable[Any],
    *,
    allow_multiple_models: bool = False,
) -> ArtifactProvenance:
    models: set[str] = set()
    tokenizers: set[str] = set()
    datasets: set[str] = set()
    assets: set[str] = set()
    coordinates: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Artifact):
            if value.model_fingerprint:
                models.add(value.model_fingerprint)
            if value.tokenizer_fingerprint:
                tokenizers.add(value.tokenizer_fingerprint)
            datasets.update(value.data_fingerprints)
            assets.update(value.asset_fingerprints)
            if value.coordinate_fingerprint:
                coordinates.add(value.coordinate_fingerprint)
            return
        if isinstance(value, list | tuple):
            for item in value:
                visit(item)
            return
        class_name = type(value).__name__
        fingerprint = getattr(value, "fingerprint", None)
        if not isinstance(fingerprint, str) or not fingerprint:
            return
        if class_name == "ModelHandle":
            models.add(fingerprint)
        elif class_name == "TokenizerHandle":
            tokenizers.add(fingerprint)
        elif class_name == "DatasetResource":
            datasets.add(fingerprint)
        elif class_name == "AssetResource":
            assets.add(fingerprint)

    for item in values:
        visit(item)
    return ArtifactProvenance(
        model_fingerprint=_one_or_none(models, "model", allow_multiple=allow_multiple_models),
        tokenizer_fingerprint=_one_or_none(
            tokenizers, "tokenizer", allow_multiple=allow_multiple_models
        ),
        data_fingerprints=tuple(sorted(datasets)),
        asset_fingerprints=tuple(sorted(assets)),
        coordinate_fingerprint=_one_or_none(
            coordinates, "coordinate", allow_multiple=allow_multiple_models
        ),
    )
