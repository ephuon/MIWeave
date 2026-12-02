from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch

from mi.core.artifacts import (
    LocalArtifactStore,
)
from mi.core.errors import MIError
from mi.core.paths import resolve_config_paths
from mi.core.progress import ProgressReporter
from mi.core.schema import ExperimentConfig
from mi.core.validation import PreflightResult
from mi.data.loading import load_records, normalize_record
from mi.runtime.assets import load_asset
from mi.runtime.context import ExecutionContext
from mi.runtime.datasets import explicit_span_fields, materialize_dataset_layouts
from mi.runtime.distributed import (
    ParallelExecution,
)
from mi.runtime.loading import environment_for_model, load_model_runtime
from mi.runtime.toy import DatasetResource, dataset_fingerprint

_RUNTIME_SEMANTICS_VERSION = "runtime-reproducibility-v5-paired-pretokenized"


def _runtime_cache_identity(config: Any) -> dict[str, Any]:
    return {
        "version": _RUNTIME_SEMANTICS_VERSION,
        "seed": int(config.seed),
        "deterministic": bool(config.deterministic),
        "device": str(config.device),
        "dtype": str(config.dtype),
        "default_batch_size": int(config.default_batch_size),
    }


def _configure_runtime_reproducibility(config: Any) -> None:
    seed = int(config.seed)
    random.seed(seed)
    torch.manual_seed(seed)
    npu = getattr(torch, "npu", None)
    if npu is not None and hasattr(npu, "manual_seed_all"):
        npu.manual_seed_all(seed)
    torch.use_deterministic_algorithms(bool(config.deterministic))


def build_context(
    config: ExperimentConfig,
    config_path: Path,
    *,
    prepared: PreflightResult | None = None,
    parallel: ParallelExecution | None = None,
) -> ExecutionContext:
    if prepared is None:
        resolved, issues = resolve_config_paths(config, config_path=config_path, check_exists=True)
        if issues:
            raise MIError(issues)
        resolved_value = dict(resolved)
        resolved_value.pop("_resolved_paths", None)
        resolved_config = ExperimentConfig.model_validate(resolved_value, strict=True)
        model_runtime = load_model_runtime(resolved_config.environment)
        model_runtimes = {
            name: load_model_runtime(environment_for_model(resolved_config.environment, model))
            for name, model in resolved_config.environment.models.items()
        }
        if any(
            runtime.tokenizer.fingerprint != model_runtime.tokenizer.fingerprint
            for runtime in model_runtimes.values()
        ):
            raise ValueError("named models must resolve to the shared tokenizer fingerprint")
        prepared_datasets: dict[str, list[dict[str, Any]]] | None = None
    else:
        if prepared.issues or prepared.resolved is None or prepared.model_runtime is None:
            raise ValueError("prepared preflight result is incomplete")
        resolved = prepared.resolved
        model_runtime = prepared.model_runtime
        model_runtimes = prepared.model_runtimes or {}
        prepared_datasets = prepared.datasets
    handle = model_runtime.handle
    tokenizer = model_runtime.tokenizer
    datasets: dict[str, DatasetResource] = {}
    required_spans = explicit_span_fields(config)
    for name, dataset_config in config.environment.data.items():
        if prepared_datasets is None:
            source = Path(resolved["environment"]["data"][name]["source"])
            raw_records = load_records(source, dataset_config.loader)
            records = [normalize_record(record, dataset_config) for record in raw_records]
        else:
            records = prepared_datasets[name]
        layouts = materialize_dataset_layouts(
            records,
            dataset_config=dataset_config,
            tokenizer_config=config.environment.tokenizer,
            tokenizer=tokenizer,
            span_fields=required_spans.get(name, frozenset()),
        )
        datasets[name] = DatasetResource(
            name,
            records,
            dataset_fingerprint(records),
            dataset_config,
            layouts,
        )
    cache_dir = Path(resolved["environment"]["runtime"]["cache_dir"])
    output_dir = Path(resolved["environment"]["runtime"]["output_dir"])
    if parallel is None or parallel.is_rank0:
        cache_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
    if parallel is not None:
        parallel.barrier()
    return ExecutionContext(
        config_path=config_path.resolve(),
        model_runtime=model_runtime,
        model_runtimes=model_runtimes,
        model=handle,
        tokenizer=tokenizer,
        datasets=datasets,
        assets={
            name: load_asset(
                name,
                value,
                str(resolved["environment"]["assets"][name]["source"]),
            )
            for name, value in config.environment.assets.items()
        },
        seed=config.environment.runtime.seed,
        cache_dir=cache_dir,
        output_dir=output_dir,
        artifact_store=LocalArtifactStore(cache_dir / "artifacts"),
        default_batch_size=config.environment.runtime.default_batch_size,
        progress=ProgressReporter(enabled=parallel is None or parallel.is_rank0),
        parallel=parallel,
    )
