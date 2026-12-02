from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml  # type: ignore[import-untyped]

from mi.core.schema import AssetConfig
from mi.runtime.checksums import validate_file_checksum

_TYPED_ASSET_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "ResidualDirection": (
        frozenset(
            {
                "model_fingerprint",
                "tokenizer_fingerprint",
                "source_component",
                "source_layer",
                "feature_dimension",
                "values",
                "direction_fingerprint",
            }
        ),
        frozenset({"provenance", "direction", "component", "layer"}),
    ),
    "ResidualDirectionSet": (
        frozenset({"directions", "model_fingerprint"}),
        frozenset({"tokenizer_fingerprint", "set_fingerprint", "provenance"}),
    ),
    "ActivationReplacementSet": (
        frozenset({"replacement_set_fingerprint", "model_fingerprint", "component", "targets"}),
        frozenset({"tokenizer_fingerprint", "source_data_fingerprint"}),
    ),
    "TokenSet": (
        frozenset({"tokens"}),
        frozenset({"tokenizer_fingerprint", "name", "description"}),
    ),
    "TextClassifierScorer": (
        frozenset({"kind"}),
        frozenset(
            {
                "labels",
                "label_space",
                "predictions",
                "revision",
                "model_fingerprint",
                "scorer_fingerprint",
            }
        ),
    ),
    "DifferentiableCircuitScorer": (
        frozenset({"kind", "objective"}),
        frozenset(
            {
                "target_field",
                "target_encoding",
                "target_token_id",
                "positive_token_id",
                "negative_token_id",
                "positive_field",
                "negative_field",
                "reduction",
                "epsilon",
                "revision",
                "model_fingerprint",
                "tokenizer_fingerprint",
            }
        ),
    ),
    "CheckpointSeriesManifest": (
        frozenset({"base_model_fingerprint", "checkpoints"}),
        frozenset({"schema_version", "description"}),
    ),
    "AttentionHeadSet": (
        frozenset({"heads"}),
        frozenset({"stage", "model_fingerprint", "selection_fingerprint"}),
    ),
}


def _validate_typed_asset(kind: str, payload: Any, source: Path) -> Any:
    contract = _TYPED_ASSET_FIELDS.get(kind)
    if contract is None:
        return payload
    if not isinstance(payload, dict):
        raise ValueError(f"typed asset {kind} payload must be an object")
    required, optional = contract
    missing = sorted(required - set(payload))
    unknown = sorted(set(payload) - required - optional)
    if missing:
        raise ValueError(f"typed asset {kind} is missing fields: {missing}")
    if unknown:
        raise ValueError(f"typed asset {kind} has unknown fields: {unknown}")
    if kind == "ResidualDirection":
        values = np.asarray(payload["values"], dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("ResidualDirection values must be a finite non-empty vector")
        if int(payload["feature_dimension"]) != values.size:
            raise ValueError("ResidualDirection feature_dimension does not match values")
        identity = {key: value for key, value in payload.items() if key != "direction_fingerprint"}
        if payload["direction_fingerprint"] != _digest(identity):
            raise ValueError("ResidualDirection fingerprint does not match its content")
    elif kind == "TokenSet":
        tokens = payload["tokens"]
        if (
            not isinstance(tokens, list)
            or not tokens
            or len(tokens) != len({repr(value) for value in tokens})
        ):
            raise ValueError("TokenSet tokens must be non-empty and unique")
    elif kind == "DifferentiableCircuitScorer":
        encoding = payload.get("target_encoding")
        if encoding not in {None, "single_token_text"}:
            raise ValueError("DifferentiableCircuitScorer target_encoding is unsupported")
        if encoding is not None and not payload.get("target_field"):
            raise ValueError("target_encoding requires target_field")
    elif kind == "CheckpointSeriesManifest":
        checkpoints = payload["checkpoints"]
        if not isinstance(checkpoints, list) or not checkpoints:
            raise ValueError("CheckpointSeriesManifest checkpoints must be non-empty")
        steps: list[int] = []
        root = source.parent.resolve()
        for item in checkpoints:
            if not isinstance(item, dict) or set(item) - {"step", "source", "checksum", "measures"}:
                raise ValueError("checkpoint entry has unknown fields")
            if not {"step", "source", "checksum"} <= set(item):
                raise ValueError("checkpoint entry requires step, source and checksum")
            steps.append(int(item["step"]))
            target = (root / str(item["source"])).resolve()
            try:
                target.relative_to(root)
            except ValueError as error:
                raise ValueError("checkpoint source escapes the manifest directory") from error
            validate_file_checksum(target, str(item["checksum"]))
            # Operators run from the materialized experiment directory, which is
            # not necessarily the manifest directory.  Resolve the already-
            # confined sidecar once so runtime loading cannot reinterpret it.
            item["source"] = str(target)
        if steps != sorted(steps) or len(steps) != len(set(steps)):
            raise ValueError("checkpoint steps must be strictly increasing")
    return payload


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class AssetResource:
    name: str
    kind: str
    source: Path
    revision: str | None
    checksum: str | None
    payload: Any
    content_digest: str
    fingerprint: str


def _load_payload(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name].tolist() for name in archive.files}
    if suffix in {".yaml", ".yml"}:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    if suffix in {".pt", ".pth"}:
        return torch.load(path, map_location="cpu", weights_only=True)
    if suffix in {".txt", ".template"}:
        return {
            "templates": [line for line in path.read_text(encoding="utf-8").splitlines() if line]
        }
    raise ValueError(f"unsupported asset file extension: {suffix or '<none>'}")


def _load_official_rome_moment(path: Path, model_revision: str | None) -> dict[str, Any]:
    match = re.search(r"transformer\.h\.(\d+)\.mlp\.c_proj", path.name)
    if match is None:
        raise ValueError("official ROME moment filename does not declare its GPT-2 layer")
    with np.load(path, allow_pickle=False) as archive:
        required = {"mom2.constructor", "mom2.count", "mom2.mom2", "sample_size"}
        if set(archive.files) != required:
            raise ValueError("official ROME moment has unexpected NPZ fields")
        constructor = str(archive["mom2.constructor"].item())
        count = int(archive["mom2.count"].item())
        sample_size = int(archive["sample_size"].item())
        raw_moment = np.asarray(archive["mom2.mom2"], dtype=np.float32)
    if constructor != "util.runningstats.SecondMoment()":
        raise ValueError("official ROME moment has an unexpected statistic constructor")
    if count <= 0 or sample_size <= 0:
        raise ValueError("official ROME moment counts must be positive")
    if raw_moment.ndim != 2 or raw_moment.shape[0] != raw_moment.shape[1]:
        raise ValueError("official ROME moment matrix must be square")
    if not np.isfinite(raw_moment).all():
        raise ValueError("official ROME moment contains non-finite values")
    return {
        "matrix": torch.from_numpy(raw_moment) / float(count),
        "layer": int(match.group(1)),
        "component": "mlp.post_activation",
        "record_count": sample_size,
        "token_count": count,
        "model_revision": model_revision,
        "source_format": "rome.runningstats.SecondMoment/v1",
    }


def load_asset(name: str, config: AssetConfig, resolved_source: str) -> AssetResource:
    source = Path(resolved_source)
    verified_checksum = validate_file_checksum(source, config.checksum)
    if config.kind == "ActivationSecondMoment" and source.suffix.lower() == ".npz":
        payload = _load_official_rome_moment(source, config.revision)
        content_digest = verified_checksum.removeprefix("sha256:")
    else:
        payload = _load_payload(source)
        content_digest = _digest(payload)
    payload = _validate_typed_asset(config.kind, payload, source)
    if config.kind in {"prompt_templates", "PromptTemplateSet", "template", "templates"}:
        if isinstance(payload, list):
            payload = {"templates": payload}
        templates = payload.get("templates") if isinstance(payload, dict) else None
        if not isinstance(templates, list) or not templates:
            raise ValueError(f"asset {name} must contain a non-empty templates list")
        if any(
            not isinstance(item, str) or item.count("{input}") + item.count("{}") != 1
            for item in templates
        ):
            raise ValueError(f"asset {name} templates must contain {{input}} or {{}} exactly once")
        payload = {
            **payload,
            "templates": [item.replace("{}", "{input}") for item in templates],
        }
    fingerprint = _digest(
        {
            "name": name,
            "kind": config.kind,
            "source": str(source.resolve()),
            "revision": config.revision,
            "checksum": verified_checksum,
            "payload": payload,
        }
    )
    return AssetResource(
        name=name,
        kind=config.kind,
        source=source.resolve(),
        revision=config.revision,
        checksum=verified_checksum,
        payload=payload,
        content_digest=content_digest,
        fingerprint=fingerprint,
    )
