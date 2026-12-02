from __future__ import annotations

from typing import Any

from mi.core.artifacts import (
    Artifact,
    ArtifactProvenance,
)
from mi.core.execution.parallel.strategies import (
    _activation_change,
    _activation_statistics,
    _contrastive_mean,
    _contrastive_pca,
    _eap,
    _rank0_finalize,
    _record_map,
    _replicated_state_change,
)
from mi.operators.registry import (
    ParallelStrategy,
)
from mi.runtime.context import ExecutionContext


def _distributed_step(
    context: ExecutionContext,
    *,
    step_index: int,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
) -> dict[str, Artifact]:
    parallel = context.parallel
    assert parallel is not None and definition.parallel_strategy is not None
    exchange = parallel.step_dir(step_index, step.id)
    if parallel.is_rank0:
        exchange.mkdir(parents=True, exist_ok=False)
    parallel.barrier()
    strategy = definition.parallel_strategy
    if strategy == ParallelStrategy.RECORD_MAP:
        return _record_map(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    elif strategy == ParallelStrategy.ASSOCIATIVE_REDUCE and step.operator in {
        "compute_activation_second_moment",
        "compute_activation_frequency",
    }:
        return _activation_statistics(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    elif (
        strategy == ParallelStrategy.GATHER_THEN_FINALIZE
        and step.operator == "fit_contrastive_pca_direction"
    ):
        return _contrastive_pca(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    elif (
        strategy == ParallelStrategy.GATHER_THEN_FINALIZE
        and step.operator == "build_contrastive_mean_direction"
    ):
        return _contrastive_mean(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    elif (
        strategy == ParallelStrategy.ASSOCIATIVE_REDUCE
        and step.operator == "select_activation_change_units"
    ):
        return _activation_change(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    elif (
        strategy == ParallelStrategy.CUSTOM_SYNCHRONIZED and step.operator == "eap.discover_circuit"
    ):
        return _eap(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    elif strategy == ParallelStrategy.REPLICATED_STATE_CHANGE:
        return _replicated_state_change(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
    else:
        return _rank0_finalize(
            context,
            parallel=parallel,
            exchange=exchange,
            definition=definition,
            step=step,
            resolved_inputs=resolved_inputs,
            runtime_params=runtime_params,
            provenance=provenance,
            strategy=strategy,
        )
