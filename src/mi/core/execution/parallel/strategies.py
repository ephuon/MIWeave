from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from mi.core.artifacts import (
    Artifact,
    ArtifactProvenance,
    stable_digest,
)
from mi.core.execution.parallel.merge import (
    _artifact_payload,
    _artifacts_from_payload,
    _merge_partial_artifacts,
    _record_order,
    _shard_inputs,
    _sort_record_rows,
)
from mi.core.execution.step import _validate_step_outputs
from mi.operators.registry import (
    ParallelStrategy,
)
from mi.runtime.context import ExecutionContext
from mi.runtime.distributed import (
    ParallelExecution,
    atomic_write_pickle,
    read_pickle,
)
from mi.runtime.toy import DatasetResource


def _record_map(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    local_inputs, has_records = _shard_inputs(resolved_inputs, parallel)
    if has_records:
        local = definition.implementation(context, local_inputs, runtime_params, step.id)
        local = _validate_step_outputs(
            local,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / f"partial-{parallel.rank}.pkl", _artifact_payload(local))
    parallel.barrier()
    if parallel.is_rank0:
        partials = [
            _artifacts_from_payload(read_pickle(path))
            for rank in range(parallel.world_size)
            if (path := exchange / f"partial-{rank}.pkl").is_file()
        ]
        merged = _merge_partial_artifacts(partials, context=context)
        merged = _validate_step_outputs(
            merged,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(merged))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))


def _activation_statistics(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    data_values = [
        value for value in resolved_inputs.values() if isinstance(value, DatasetResource)
    ]
    if len(data_values) != 1:
        raise ValueError(f"{step.operator} requires exactly one DatasetView for parallel reduce")
    global_data = data_values[0]
    local_params = dict(runtime_params)
    selected_ids: set[str] | None = None
    if step.operator == "compute_activation_second_moment":
        records = list(global_data.records)
        sample_size = runtime_params.get("sample_size")
        if sample_size is not None and int(sample_size) < len(records):
            if runtime_params.get("sample_mode", "random") == "random":
                records = random.Random(context.seed_for(step.id)).sample(records, int(sample_size))
            else:
                records = records[: int(sample_size)]
        selected_ids = {str(record["id"]) for record in records}
        local_params.pop("sample_size", None)
    elif runtime_params.get("max_tokens_per_group") is not None:
        group_by = str(runtime_params["group_by"])
        limit = int(runtime_params["max_tokens_per_group"])
        totals: dict[Any, int] = {}
        for record in global_data.records:
            group = record.get("_groups", {}).get(group_by)
            totals[group] = totals.get(group, 0) + len(
                context.tokenizer.encode(str(record["input"]))
            )
        if any(total > limit for total in totals.values()):
            # A binding token cap is order-sensitive; preserve exact semantics on rank 0.
            if parallel.is_rank0:
                result = definition.implementation(
                    context, resolved_inputs, runtime_params, step.id
                )
                result = _validate_step_outputs(
                    result,
                    definition=definition,
                    step_id=step.id,
                    operator=step.operator,
                    provenance=provenance,
                )
                for artifact in result.values():
                    if isinstance(artifact.payload, dict):
                        artifact.payload.pop("_parallel_activation_counts", None)
                        artifact.fingerprint = artifact.computed_fingerprint()
                atomic_write_pickle(exchange / "result.pkl", _artifact_payload(result))
            parallel.barrier()
            return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))
        local_params.pop("max_tokens_per_group", None)
    local_inputs, has_records = _shard_inputs(resolved_inputs, parallel)
    if selected_ids is not None:
        for port, value in list(local_inputs.items()):
            if isinstance(value, DatasetResource):
                chosen = [record for record in value.records if str(record["id"]) in selected_ids]
                local_inputs[port] = DatasetResource(
                    value.name,
                    chosen,
                    value.fingerprint,
                    value.config,
                    {record["id"]: value.layouts[record["id"]] for record in chosen},
                )
        has_records = any(
            isinstance(value, DatasetResource) and value.records for value in local_inputs.values()
        )
    if has_records:
        context.parallel_partial = True
        try:
            partial = definition.implementation(context, local_inputs, local_params, step.id)
        finally:
            context.parallel_partial = False
        partial = _validate_step_outputs(
            partial,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / f"partial-{parallel.rank}.pkl", _artifact_payload(partial))
    parallel.barrier()
    if parallel.is_rank0:
        partials = [
            _artifacts_from_payload(read_pickle(path))
            for rank in range(parallel.world_size)
            if (path := exchange / f"partial-{rank}.pkl").is_file()
        ]
        if not partials:
            raise ValueError(f"{step.operator} received no records on any rank")
        if step.operator == "compute_activation_second_moment":
            artifacts = [partial["moment"] for partial in partials]
            total = sum(int(artifact.payload["token_count"]) for artifact in artifacts)
            gram: torch.Tensor | None = None
            for artifact in artifacts:
                local_gram = torch.tensor(artifact.payload["_parallel_gram"], dtype=torch.float64)
                gram = local_gram if gram is None else gram + local_gram
            assert gram is not None
            payload = dict(artifacts[0].payload)
            payload.pop("_parallel_gram", None)
            payload["matrix"] = (gram / total).float().tolist()
            payload["token_count"] = total
            condition = torch.linalg.cond(torch.tensor(payload["matrix"], dtype=torch.float64))
            if not torch.isfinite(condition) or float(condition) > 1.0e6:
                # Tiny or low-rank corpora can make MEMIT/ROME solves amplify
                # sub-ULP changes caused by associative regrouping.  Preserve
                # the authoritative single-record order for that exceptional
                # case while retaining partial reduction for well-conditioned
                # paper-scale statistics.
                fallback = definition.implementation(
                    context, resolved_inputs, runtime_params, step.id
                )["moment"]
                payload = dict(fallback.payload)
                payload.pop("_parallel_gram", None)
            merged = {
                "moment": Artifact(
                    "ActivationSecondMoment",
                    payload,
                    step.id,
                    step.operator,
                )
            }
        else:
            artifacts = [partial["frequency"] for partial in partials]
            group_by = str(runtime_params["group_by"])
            groups: list[Any] = []
            for record in global_data.records:
                group = record.get("_groups", {}).get(group_by)
                if group not in groups:
                    groups.append(group)
            layers = list(artifacts[0].payload["coordinates"]["layer"])
            counts: dict[tuple[str, int], torch.Tensor] = {}
            group_totals: dict[str, int] = {}
            group_values: dict[str, Any] = {}
            for artifact in artifacts:
                for entry in artifact.payload["_parallel_activation_counts"]:
                    group = entry["group"]
                    key = json.dumps(group, ensure_ascii=False, sort_keys=True)
                    group_values[key] = group
                    group_totals[key] = group_totals.get(key, 0) + int(entry["token_count"])
                    for layer in layers:
                        value = torch.tensor(entry["layers"][str(layer)], dtype=torch.int64)
                        coordinate = (key, int(layer))
                        counts[coordinate] = counts.get(coordinate, torch.zeros_like(value)) + value
            values = []
            token_counts: dict[Any, int] = {}
            for group in groups:
                key = json.dumps(group, ensure_ascii=False, sort_keys=True)
                token_counts[group] = group_totals[key]
                values.append(
                    [
                        (counts[(key, int(layer))].float() / group_totals[key]).tolist()
                        for layer in layers
                    ]
                )
            first_payload = artifacts[0].payload
            neuron_count = len(values[0][0])
            identity = {
                "model": first_payload["model_fingerprint"],
                "data": first_payload["data_fingerprint"],
                "tokenizer": first_payload["tokenizer_fingerprint"],
                "component": first_payload["component"],
                "threshold": first_payload["activation_threshold"],
                "groups": groups,
                "layers": layers,
                "values": values,
            }
            payload = {
                "scores_fingerprint": stable_digest(identity),
                "model_fingerprint": first_payload["model_fingerprint"],
                "data_fingerprint": first_payload["data_fingerprint"],
                "tokenizer_fingerprint": first_payload["tokenizer_fingerprint"],
                "component": first_payload["component"],
                "activation_threshold": first_payload["activation_threshold"],
                "dimensions": [group_by, "layer", "neuron"],
                "coordinates": {
                    group_by: groups,
                    "layer": layers,
                    "neuron": list(range(neuron_count)),
                },
                "values": values,
                "token_counts": token_counts,
            }
            merged = {"frequency": Artifact("GroupedNeuronScores", payload, step.id, step.operator)}
        merged = _validate_step_outputs(
            merged,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(merged))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))


def _contrastive_pca(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    local_inputs, has_records = _shard_inputs(resolved_inputs, parallel)
    if has_records:
        context.parallel_partial = True
        try:
            partial = definition.implementation(context, local_inputs, runtime_params, step.id)
        finally:
            context.parallel_partial = False
        partial = _validate_step_outputs(
            partial,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / f"partial-{parallel.rank}.pkl", _artifact_payload(partial))
    parallel.barrier()
    if parallel.is_rank0:
        directions = [
            _artifacts_from_payload(read_pickle(path))["direction"]
            for rank in range(parallel.world_size)
            if (path := exchange / f"partial-{rank}.pkl").is_file()
        ]
        order = _record_order(context)
        difference_rows: list[tuple[str, list[float]]] = []
        for artifact in directions:
            difference_rows.extend(
                (str(record_id), values)
                for record_id, values in zip(
                    artifact.payload["_parallel_record_ids"],
                    artifact.payload["_parallel_differences"],
                    strict=True,
                )
            )
        difference_rows.sort(key=lambda item: order.get(item[0], len(order)))
        differences = torch.tensor([values for _, values in difference_rows], dtype=torch.float64)
        matrix = torch.cat((differences / 2, -differences / 2), dim=0)
        _, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        vector = vh[0]
        positive_larger = (differences @ vector > 0).sum()
        positive_smaller = (differences @ vector < 0).sum()
        if positive_smaller > positive_larger:
            vector = -vector
        explained = float(singular[0].square() / singular.square().sum().clamp_min(1e-30))
        payload = dict(directions[0].payload)
        payload.pop("_parallel_record_ids", None)
        payload.pop("_parallel_differences", None)
        values = vector.float().tolist()
        payload["values"] = values
        payload["direction"] = values
        identity = {
            key: payload[key]
            for key in (
                "model_fingerprint",
                "tokenizer_fingerprint",
                "source_component",
                "source_layer",
                "feature_dimension",
                "values",
                "provenance",
            )
        }
        payload["direction_fingerprint"] = stable_digest(identity)
        diagnostics = {
            "rows": [
                {
                    "layer": int(runtime_params["layer"]),
                    "sample_count": len(difference_rows),
                    "explained_variance_ratio": explained,
                    "singular_value": float(singular[0]),
                }
            ]
        }
        merged = {
            "direction": Artifact("ResidualDirection", payload, step.id, step.operator),
            "diagnostics": Artifact("DirectionFitTable", diagnostics, step.id, step.operator),
        }
        merged = _validate_step_outputs(
            merged,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(merged))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))


def _contrastive_mean(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    local_inputs, has_records = _shard_inputs(resolved_inputs, parallel)
    if has_records:
        context.parallel_partial = True
        try:
            partial = definition.implementation(context, local_inputs, runtime_params, step.id)
        finally:
            context.parallel_partial = False
        partial = _validate_step_outputs(
            partial,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / f"partial-{parallel.rank}.pkl", _artifact_payload(partial))
    parallel.barrier()
    if parallel.is_rank0:
        mean_partials = [
            _artifacts_from_payload(read_pickle(path))["direction"]
            for rank in range(parallel.world_size)
            if (path := exchange / f"partial-{rank}.pkl").is_file()
        ]
        total = sum(int(artifact.payload["_parallel_count"]) for artifact in mean_partials)
        positive = sum(
            (
                torch.tensor(artifact.payload["_parallel_positive_sum"], dtype=torch.float64)
                for artifact in mean_partials
            ),
            start=torch.zeros(
                len(mean_partials[0].payload["_parallel_positive_sum"]),
                dtype=torch.float64,
            ),
        )
        negative = sum(
            (
                torch.tensor(artifact.payload["_parallel_negative_sum"], dtype=torch.float64)
                for artifact in mean_partials
            ),
            start=torch.zeros_like(positive),
        )
        vector = (positive - negative) / total
        if runtime_params["normalization"] == "l2":
            vector = vector / vector.norm()
        payload = dict(mean_partials[0].payload)
        for private in (
            "_parallel_positive_sum",
            "_parallel_negative_sum",
            "_parallel_count",
        ):
            payload.pop(private, None)
        values = vector.float().tolist()
        payload["values"] = values
        payload["direction"] = values
        identity = {
            key: payload[key]
            for key in (
                "model_fingerprint",
                "tokenizer_fingerprint",
                "source_component",
                "source_layer",
                "feature_dimension",
                "values",
                "provenance",
            )
        }
        payload["direction_fingerprint"] = stable_digest(identity)
        merged = {"direction": Artifact("ResidualDirection", payload, step.id, step.operator)}
        merged = _validate_step_outputs(
            merged,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(merged))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))


def _activation_change(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    local_inputs, has_records = _shard_inputs(resolved_inputs, parallel)
    if has_records:
        partial = definition.implementation(context, local_inputs, runtime_params, step.id)
        partial = _validate_step_outputs(
            partial,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / f"partial-{parallel.rank}.pkl", _artifact_payload(partial))
    parallel.barrier()
    if parallel.is_rank0:
        partials = [
            _artifacts_from_payload(read_pickle(path))
            for rank in range(parallel.world_size)
            if (path := exchange / f"partial-{rank}.pkl").is_file()
        ]
        if not partials:
            raise ValueError("activation-change selection received no records")
        scores = [partial["scores"] for partial in partials]
        first = scores[0].payload
        layers = [int(layer) for layer in first["layers"]]
        sums: dict[int, torch.Tensor] = {}
        completions: list[dict[str, Any]] = []
        occurrence_count = 0
        for artifact in scores:
            occurrence_count += int(artifact.payload["token_occurrence_count"])
            completions.extend(artifact.payload["_parallel_completion_identities"])
            for layer in layers:
                value = torch.tensor(
                    artifact.payload["_parallel_sum_squares"][str(layer)],
                    dtype=torch.float32,
                )
                sums[layer] = sums.get(layer, torch.zeros_like(value)) + value
        candidates: list[tuple[float, int, int]] = []
        for layer in layers:
            rms = torch.sqrt(sums[layer] / occurrence_count)
            candidates.extend(
                (float(score), layer, neuron) for neuron, score in enumerate(rms.tolist())
            )
        ranked = sorted(candidates, key=lambda item: (-item[0], item[1], item[2]))
        selection_config = first["selection"]
        if selection_config["mode"] == "top_k":
            keep = min(int(selection_config["k"]), len(ranked))
        else:
            keep = math.ceil(float(selection_config["fraction"]) * len(ranked))
        selected = {(layer, neuron) for _, layer, neuron in ranked[:keep]}
        ranks = {(layer, neuron): index + 1 for index, (_, layer, neuron) in enumerate(ranked)}
        rows = [
            {
                "layer": layer,
                "neuron": neuron,
                "rms_change": score,
                "rank": ranks[(layer, neuron)],
                "selected": (layer, neuron) in selected,
            }
            for score, layer, neuron in sorted(candidates, key=lambda item: (item[1], item[2]))
        ]
        order = _record_order(context)
        completions = _sort_record_rows(completions, order)
        generation = (
            stable_digest(
                {
                    "strategy": "greedy",
                    "max_new_tokens": runtime_params["max_new_tokens"],
                    "stop_on_eos": runtime_params["stop_on_eos"],
                    "completions": completions,
                }
            )
            if first["token_scope"] == "completion"
            else None
        )
        score_identity = {
            "reference_model": first["reference_model"],
            "model": first["model"],
            "tokenizer": first["tokenizer"],
            "data": first["data"],
            "component": first["component"],
            "layers": layers,
            "token_scope": first["token_scope"],
            "generation": generation,
            "selection": selection_config,
            "rows": rows,
        }
        scores_fingerprint = stable_digest(score_identity)
        grouped: dict[str, list[int]] = defaultdict(list)
        for layer, neuron in sorted(selected):
            grouped[str(layer)].append(neuron)
        selection_identity = {
            "scores_fingerprint": scores_fingerprint,
            "component": first["component"],
            "layers": dict(grouped),
        }
        score_payload = {
            **score_identity,
            "scores_fingerprint": scores_fingerprint,
            "candidate_unit_count": len(candidates),
            "selected_unit_count": keep,
            "token_occurrence_count": occurrence_count,
        }
        selection_payload = {
            **selection_identity,
            "selection_fingerprint": stable_digest(selection_identity),
            "model_fingerprint": first["model"],
            "reference_model_fingerprint": first["reference_model"],
        }
        merged = {
            "scores": Artifact("UnitChangeScoreTable", score_payload, step.id, step.operator),
            "selection": Artifact("NeuronSelection", selection_payload, step.id, step.operator),
        }
        merged = _validate_step_outputs(
            merged,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(merged))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))


def _eap(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    local_inputs, has_records = _shard_inputs(resolved_inputs, parallel)
    if has_records:
        local = definition.implementation(context, local_inputs, runtime_params, step.id)
        local = _validate_step_outputs(
            local,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        local_data = next(
            value for value in local_inputs.values() if isinstance(value, DatasetResource)
        )
        atomic_write_pickle(
            exchange / f"partial-{parallel.rank}.pkl",
            {
                "artifacts": _artifact_payload(local),
                "record_ids": [record["id"] for record in local_data.records],
            },
        )
    parallel.barrier()
    if parallel.is_rank0:
        partial_values = [
            read_pickle(path)
            for rank in range(parallel.world_size)
            if (path := exchange / f"partial-{rank}.pkl").is_file()
        ]
        if not partial_values:
            raise ValueError("EAP received no records")
        global_order = _record_order(context)
        edge_values: dict[str, dict[str, Any]] = {}
        candidate_fingerprint: str | None = None
        for partial_value in partial_values:
            eap_artifacts = _artifacts_from_payload(partial_value["artifacts"])
            circuit_payload = eap_artifacts["circuit"].payload
            current = circuit_payload["candidate_graph_fingerprint"]
            if candidate_fingerprint not in {None, current}:
                raise ValueError("EAP ranks constructed different candidate graphs")
            candidate_fingerprint = current
            record_ids = partial_value["record_ids"]
            for row in eap_artifacts["attributions"].payload["rows"]:
                contributions = row["per_record_contributions"]
                if len(contributions) != len(record_ids):
                    raise ValueError("EAP partial contribution count does not match shard")
                entry = edge_values.setdefault(
                    str(row["edge"]),
                    {
                        "edge": row["edge"],
                        "sender": row["sender"],
                        "receiver": row["receiver"],
                        "values": {},
                    },
                )
                entry["values"].update(
                    {
                        str(record_id): value
                        for record_id, value in zip(record_ids, contributions, strict=True)
                    }
                )
        eap_rows: list[dict[str, Any]] = []
        for entry in edge_values.values():
            ordered_contributions: list[float] = [
                value
                for _, value in sorted(
                    entry["values"].items(),
                    key=lambda item: global_order.get(item[0], len(global_order)),
                )
            ]
            eap_rows.append(
                {
                    "edge": entry["edge"],
                    "sender": entry["sender"],
                    "receiver": entry["receiver"],
                    "per_record_contributions": ordered_contributions,
                    "score": float(
                        sum(abs(value) for value in ordered_contributions)
                        / len(ordered_contributions)
                    ),
                    "reduction": "mean_absolute",
                }
            )
        eap_ordered = sorted(eap_rows, key=lambda row: (-float(row["score"]), str(row["edge"])))
        kept = eap_ordered[: int(runtime_params["selection"]["k"])]
        circuit = {
            "edges": [row["edge"] for row in kept],
            "algorithm": "eap-corrupted-minus-clean-dot-clean-gradient/v1",
            "dataset_reduction": "mean_absolute",
            "candidate_graph_fingerprint": candidate_fingerprint,
        }
        circuit["fingerprint"] = stable_digest(circuit)
        merged = {
            "circuit": Artifact("CircuitGraph", circuit, step.id, step.operator),
            "attributions": Artifact(
                "EdgeAttributionTable", {"rows": eap_ordered}, step.id, step.operator
            ),
        }
        merged = _validate_step_outputs(
            merged,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(merged))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))


def _replicated_state_change(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    local = definition.implementation(context, resolved_inputs, runtime_params, step.id)
    local = _validate_step_outputs(
        local,
        definition=definition,
        step_id=step.id,
        operator=step.operator,
        provenance=provenance,
    )
    if parallel.is_rank0 and all(value.cacheable for value in local.values()):
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(local))
    parallel.barrier()
    return local


def _rank0_finalize(
    context: ExecutionContext,
    *,
    parallel: ParallelExecution,
    exchange: Path,
    definition: Any,
    step: Any,
    resolved_inputs: dict[str, Any],
    runtime_params: dict[str, Any],
    provenance: ArtifactProvenance,
    strategy: ParallelStrategy,
) -> dict[str, Artifact]:
    # Global estimators and custom synchronized operators currently execute their
    # numerically authoritative finalize on rank 0.  Their record-producing
    # predecessors have already been gathered in canonical dataset order.
    if parallel.is_rank0:
        result = definition.implementation(context, resolved_inputs, runtime_params, step.id)
        result = _validate_step_outputs(
            result,
            definition=definition,
            step_id=step.id,
            operator=step.operator,
            provenance=provenance,
        )
        if not all(value.cacheable for value in result.values()):
            raise ValueError(
                f"{strategy} operator {step.operator} produced a runtime-only artifact"
            )
        atomic_write_pickle(exchange / "result.pkl", _artifact_payload(result))
    parallel.barrier()
    return _artifacts_from_payload(read_pickle(exchange / "result.pkl"))
