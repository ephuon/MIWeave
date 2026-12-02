from __future__ import annotations

import platform
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from mi.core.artifacts import (
    Artifact,
    stable_digest,
)
from mi.core.errors import MIError, ValidationIssue, ValidationPhase
from mi.core.execution.context import (
    _configure_runtime_reproducibility,
    _runtime_cache_identity,
    build_context,
)
from mi.core.execution.parallel.dispatch import _distributed_step
from mi.core.execution.parallel.launch import _launch_parallel
from mi.core.execution.parallel.merge import _artifact_payload, _artifacts_from_payload
from mi.core.execution.persistence import _persist_run
from mi.core.execution.references import _materialize_runtime_params, _resolve_runtime_reference
from mi.core.execution.step import _step_provenance, _validate_step_outputs
from mi.core.references import StepReference, parse_reference
from mi.core.schema import ExperimentConfig
from mi.core.validation import preflight
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import (
    OperatorRegistry,
    build_default_registry,
)
from mi.runtime.distributed import (
    PARTITIONER_VERSION,
    REDUCER_VERSION,
    ParallelExecution,
    atomic_write_pickle,
    read_pickle,
)


@dataclass
class RunResult:
    run_id: str
    outputs: dict[str, Artifact]
    manifest_path: Path
    cache_hits: int


def _execute_once(
    config: ExperimentConfig,
    *,
    config_path: Path,
    registry: OperatorRegistry,
    parallel: ParallelExecution | None = None,
) -> RunResult:
    _configure_runtime_reproducibility(config.environment.runtime)
    install_builtin_implementations(registry)
    prepared = preflight(
        config,
        registry,
        config_path=config_path,
        through=ValidationPhase.OUTPUT,
    )
    if prepared.issues:
        raise MIError(prepared.issues)
    context = build_context(config, config_path, prepared=prepared, parallel=parallel)
    config_fingerprint = stable_digest(
        {"config": config.model_dump(mode="json"), "path": str(config_path.resolve())}
    )
    if parallel is None or parallel.is_rank0:
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        proposed_run_id = f"{timestamp}-{config_fingerprint[:12]}-{uuid.uuid4().hex[:8]}"
    else:
        proposed_run_id = None
    run_id = (
        proposed_run_id if parallel is None else parallel.broadcast_text(proposed_run_id, source=0)
    )
    assert run_id is not None
    step_outputs: dict[str, dict[str, Artifact]] = {}
    cache_hits = 0
    statuses = []
    for step_index, step in enumerate(config.steps, start=1):
        with context.progress.step(step.id, step_index, len(config.steps)) as progress:
            definition = registry.get(step.operator)
            assert definition is not None
            if not definition.implementation_available:
                raise MIError(
                    [
                        ValidationIssue(
                            "MI-OP-002",
                            ValidationPhase.RUNTIME,
                            f"operator implementation is unavailable: {step.operator}",
                            step_id=step.id,
                            operator=step.operator,
                        )
                    ]
                )
            runtime_params = _materialize_runtime_params(definition, step, context)
            resolved_inputs: dict[str, Any] = {}
            input_fingerprints: list[str] = []
            for port, raw in step.inputs.items():
                if isinstance(raw, list):
                    resolved_inputs[port] = [
                        _resolve_runtime_reference(item, context, step_outputs) for item in raw
                    ]
                else:
                    resolved_inputs[port] = _resolve_runtime_reference(raw, context, step_outputs)
                values = (
                    resolved_inputs[port]
                    if isinstance(resolved_inputs[port], list)
                    else [resolved_inputs[port]]
                )
                for value in values:
                    fingerprint = getattr(value, "fingerprint", None)
                    if fingerprint:
                        input_fingerprints.append(fingerprint)
            step_key = stable_digest(
                {
                    "step": {
                        **step.model_dump(mode="json"),
                        "params": runtime_params,
                    },
                    "operator_implementation": definition.implementation_version,
                    "runtime": _runtime_cache_identity(config.environment.runtime),
                    "inputs": input_fingerprints,
                    "model": context.model.fingerprint,
                    "tokenizer": context.tokenizer.fingerprint,
                    **(
                        {
                            "parallel": {
                                "mode": parallel.mode,
                                "world_size": parallel.world_size,
                                "partitioner": PARTITIONER_VERSION,
                                "reducer": REDUCER_VERSION,
                                "operator_parallel_version": definition.parallel_version,
                            }
                        }
                        if parallel is not None
                        else {}
                    ),
                }
            )
            provenance = _step_provenance(
                resolved_inputs,
                context=context,
                model_dependent=bool(definition.required_operations),
                allow_multiple_models=definition.allows_multiple_models,
            )
            if parallel is None:
                cached = context.artifact_store.load_step(
                    step_key,
                    implementation_version=definition.implementation_version,
                )
            else:
                cache_exchange = parallel.step_dir(step_index, step.id).with_name(
                    f"{step_index:04d}-{step.id}-cache"
                )
                if parallel.is_rank0:
                    cached = context.artifact_store.load_step(
                        step_key,
                        implementation_version=definition.implementation_version,
                    )
                    atomic_write_pickle(
                        cache_exchange / "decision.pkl",
                        {
                            "hit": cached is not None,
                            "artifacts": _artifact_payload(cached) if cached is not None else {},
                        },
                    )
                parallel.barrier()
                decision = read_pickle(cache_exchange / "decision.pkl")
                cached = _artifacts_from_payload(decision["artifacts"]) if decision["hit"] else None
            if cached:
                step_outputs[step.id] = _validate_step_outputs(
                    cached,
                    definition=definition,
                    step_id=step.id,
                    operator=step.operator,
                    provenance=provenance,
                )
                cache_hits += 1
                statuses.append({"step": step.id, "status": "cached", "key": step_key})
                progress.status = "cached"
                continue
            try:
                if parallel is None:
                    outputs = definition.implementation(
                        context, resolved_inputs, runtime_params, step.id
                    )
                else:
                    outputs = _distributed_step(
                        context,
                        step_index=step_index,
                        definition=definition,
                        step=step,
                        resolved_inputs=resolved_inputs,
                        runtime_params=runtime_params,
                        provenance=provenance,
                    )
            except Exception as error:
                raise MIError(
                    [
                        ValidationIssue(
                            "MI-RUN-001",
                            ValidationPhase.RUNTIME,
                            str(error),
                            step_id=step.id,
                            operator=step.operator,
                        )
                    ]
                ) from error
            if parallel is None:
                outputs = _validate_step_outputs(
                    outputs,
                    definition=definition,
                    step_id=step.id,
                    operator=step.operator,
                    provenance=provenance,
                )
            step_outputs[step.id] = outputs
            if parallel is None or parallel.is_rank0:
                context.artifact_store.save_step(
                    step_key,
                    outputs,
                    implementation_version=definition.implementation_version,
                )
            statuses.append({"step": step.id, "status": "executed", "key": step_key})

    selected: dict[str, Artifact] = {}
    for raw in config.outputs:
        reference = parse_reference(raw)
        assert isinstance(reference, StepReference)
        selected[raw] = step_outputs[reference.step_id][reference.output_port]
    manifest = {
        "run_id": run_id,
        "config_fingerprint": config_fingerprint,
        "schema_version": config.schema_version,
        "config_path": str(config_path.resolve()),
        "resolved_config": prepared.resolved,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "runtime_semantics": _runtime_cache_identity(config.environment.runtime),
            "deterministic_algorithms_enabled": (torch.are_deterministic_algorithms_enabled()),
        },
        "model_fingerprint": context.model.fingerprint,
        "tokenizer_fingerprint": context.tokenizer.fingerprint,
        "steps": statuses,
        "warnings": [],
    }
    if parallel is not None:
        parallel_steps = []
        for step in config.steps:
            step_definition = registry.get(step.operator)
            assert step_definition is not None
            parallel_steps.append(
                {
                    "step": step.id,
                    "operator": step.operator,
                    "strategy": str(step_definition.parallel_strategy),
                }
            )
        manifest["parallel_execution"] = {
            **parallel.manifest_payload(),
            "steps": parallel_steps,
        }
    if parallel is None or parallel.is_rank0:
        manifest_path = _persist_run(
            context,
            run_id=run_id,
            selected=selected,
            manifest=manifest,
        )
    else:
        manifest_path = context.output_dir / run_id / "manifest.json"
    if parallel is not None:
        parallel.barrier()
    return RunResult(run_id, selected, manifest_path, cache_hits)


def execute(
    config: ExperimentConfig, *, config_path: Path, registry: OperatorRegistry | None = None
) -> RunResult:
    parallel_config = config.environment.runtime.parallel
    if parallel_config is None:
        return _execute_once(
            config, config_path=config_path, registry=registry or build_default_registry()
        )
    return _launch_parallel(
        config, config_path=config_path, registry=registry, parallel_config=parallel_config
    )
