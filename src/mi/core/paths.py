from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mi.core.errors import ValidationIssue, ValidationPhase
from mi.core.schema import ExperimentConfig
from mi.runtime.checksums import parse_checksum


@dataclass(frozen=True)
class ResolvedPath:
    declared: str
    base_dir: Path
    absolute: Path


def is_local_path(value: str) -> bool:
    if value.startswith(("./", "../", ".\\", "..\\")):
        return True
    return Path(value).is_absolute()


def is_local_model_source(value: str, *, config_path: Path) -> bool:
    """Disambiguate provider identifiers from local model/tokenizer paths.

    Data, asset, cache, and output sources are unconditionally local in Core
    v1. Model and tokenizer sources remain provider identifiers unless they
    use explicit path syntax or already exist relative to the YAML file.
    """

    if is_local_path(value):
        return True
    if "://" in value:
        return False
    return (config_path.resolve().parent / value).exists()


def resolve_path(declared: str, *, config_path: Path) -> ResolvedPath:
    config_path = config_path.resolve()
    raw = Path(declared)
    absolute = raw.resolve() if raw.is_absolute() else (config_path.parent / raw).resolve()
    return ResolvedPath(declared=declared, base_dir=config_path.parent, absolute=absolute)


def _set_nested(mapping: dict[str, Any], keys: tuple[str, ...], value: Any) -> None:
    cursor = mapping
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = value


def resolve_config_paths(
    config: ExperimentConfig,
    *,
    config_path: Path,
    check_exists: bool,
) -> tuple[dict[str, Any], list[ValidationIssue]]:
    resolved = deepcopy(config.model_dump(mode="json"))
    issues: list[ValidationIssue] = []
    candidates: list[tuple[tuple[str, ...], str, bool]] = []
    model_source = config.environment.model.source
    if is_local_model_source(model_source, config_path=config_path):
        candidates.append((("environment", "model", "source"), model_source, True))
    for name, model in config.environment.models.items():
        if is_local_model_source(model.source, config_path=config_path):
            candidates.append((("environment", "models", name, "source"), model.source, True))
    tokenizer_source = config.environment.tokenizer.source
    if (
        isinstance(tokenizer_source, str)
        and tokenizer_source != "inherit"
        and is_local_model_source(tokenizer_source, config_path=config_path)
    ):
        candidates.append((("environment", "tokenizer", "source"), tokenizer_source, True))
    for name, dataset in config.environment.data.items():
        candidates.append((("environment", "data", name, "source"), dataset.source, True))
    for name, asset in config.environment.assets.items():
        candidates.append((("environment", "assets", name, "source"), asset.source, True))
    runtime = config.environment.runtime
    candidates.append((("environment", "runtime", "cache_dir"), runtime.cache_dir, False))
    output_dir = runtime.output_dir or f"./runs/{config.experiment.name}"
    candidates.append((("environment", "runtime", "output_dir"), output_dir, False))

    path_manifest: dict[str, dict[str, str]] = {}
    if check_exists:
        revisions = [
            ("environment.model.revision", config.environment.model.revision),
            *[
                (f"environment.models.{name}.revision", model.revision)
                for name, model in config.environment.models.items()
            ],
            ("environment.tokenizer.revision", config.environment.tokenizer.revision),
            *[
                (f"environment.data.{name}.revision", dataset.revision)
                for name, dataset in config.environment.data.items()
            ],
            *[
                (f"environment.assets.{name}.revision", asset.revision)
                for name, asset in config.environment.assets.items()
            ],
        ]
        for field_path, revision in revisions:
            if revision and "<replace-" in revision:
                issues.append(
                    ValidationIssue(
                        code="MI-REV-001",
                        phase=ValidationPhase.RESOLVE,
                        message=f"unresolved revision placeholder at {field_path}",
                        config_path=str(config_path),
                        field_path=field_path,
                        expected="fixed immutable revision",
                        observed=revision,
                    )
                )
        for field_path, checksum in [
            *[
                (f"environment.data.{name}.checksum", dataset.checksum)
                for name, dataset in config.environment.data.items()
            ],
            *[
                (f"environment.assets.{name}.checksum", asset.checksum)
                for name, asset in config.environment.assets.items()
            ],
        ]:
            if checksum is None:
                continue
            try:
                parse_checksum(checksum)
            except ValueError as error:
                issues.append(
                    ValidationIssue(
                        code="MI-CHECKSUM-001",
                        phase=ValidationPhase.RESOLVE,
                        message=str(error),
                        config_path=str(config_path),
                        field_path=field_path,
                        expected="sha256:<64 hexadecimal digits>",
                        observed=checksum,
                    )
                )
        models = [
            ("environment.model", config.environment.model),
            *[
                (f"environment.models.{name}", model)
                for name, model in config.environment.models.items()
            ],
        ]
        for field_prefix, model in models:
            if (
                model.backend != "toy"
                and not is_local_model_source(model.source, config_path=config_path)
                and not model.revision
            ):
                issues.append(
                    ValidationIssue(
                        code="MI-REV-002",
                        phase=ValidationPhase.RESOLVE,
                        message="remote model source requires a fixed revision",
                        config_path=str(config_path),
                        field_path=f"{field_prefix}.revision",
                        expected="fixed immutable revision",
                        observed=model.revision,
                    )
                )
    for keys, declared, must_exist in candidates:
        item = resolve_path(declared, config_path=config_path)
        field_path = ".".join(keys)
        _set_nested(resolved, keys, str(item.absolute))
        path_manifest[field_path] = {
            "declared": item.declared,
            "resolved": str(item.absolute),
        }
        if check_exists and must_exist and not item.absolute.exists():
            issues.append(
                ValidationIssue(
                    code="MI-PATH-001",
                    phase=ValidationPhase.RESOLVE,
                    message=f"resource does not exist: {item.absolute}",
                    config_path=str(config_path),
                    field_path=field_path,
                    expected="existing local resource",
                    observed=str(item.absolute),
                )
            )
    resolved["_resolved_paths"] = path_manifest
    return resolved, issues
