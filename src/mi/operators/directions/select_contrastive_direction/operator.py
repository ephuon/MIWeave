from __future__ import annotations

import math
from contextlib import ExitStack
from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors, _layers
from mi.operators.shared.directions import _direction_payload
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext
from mi.runtime.toy import DatasetResource


def select_contrastive_direction(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, validation_data = _data(inputs, "train_data"), _data(inputs, "validation_data")
    runtime = shared_runtime._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    positive, negative = params["positive_value"], params["negative_value"]
    if {str(record["id"]) for record in data.records} & {
        str(record["id"]) for record in validation_data.records
    }:
        raise ValueError("contrastive train and validation record IDs must be disjoint")
    target_input = inputs["target_tokens"]
    target_payload = _payload(target_input)
    target_ids = target_payload.get("token_ids", target_payload.get("tokens"))
    if (
        not isinstance(target_ids, list)
        or not target_ids
        or len(target_ids) != len(set(target_ids))
        or any(not isinstance(value, int) or value < 0 for value in target_ids)
    ):
        raise ValueError("target token set must contain unique nonnegative token IDs")
    if getattr(target_input, "model_fingerprint", None) not in {None, runtime.handle.fingerprint}:
        raise ValueError("target token set model fingerprint does not match")
    if getattr(target_input, "tokenizer_fingerprint", None) not in {
        None,
        ctx.tokenizer.fingerprint,
    }:
        raise ValueError("target token set tokenizer fingerprint does not match")

    def class_value(source_data: DatasetResource, record: dict[str, Any]) -> Any:
        pairing = source_data.config.pairing
        if pairing is not None:
            if pairing.mode != "labeled" or pairing.field is None:
                raise ValueError("contrastive direction data must use labeled pairing")
            if pairing.field not in record:
                raise ValueError("contrastive labeled pairing field is missing from a record")
            value = record[pairing.field]
            if value not in {positive, negative}:
                raise ValueError(
                    "contrastive classes are missing or a record has an unexpected label"
                )
            return value
        values = record.get("_groups", {})
        matches = [value for value in values.values() if value in {positive, negative}]
        if len(matches) != 1:
            raise ValueError(
                "contrastive classes are missing or a record belongs to multiple classes"
            )
        return matches[0]

    def forward_distribution(
        source_data: DatasetResource,
        record: dict[str, Any],
        contexts: list[Any] | None = None,
    ) -> torch.Tensor:
        layout = shared_capture._record_layout(source_data, record)
        ids, mask = shared_capture._layout_tensors(runtime, layout)
        with ExitStack() as stack:
            for context in contexts or []:
                stack.enter_context(context)
            output = runtime.forward(ids, attention_mask=mask, use_cache=False)
        last = list(layout.valid_positions)[-1]
        logits = output.logits[0, last].detach().float().cpu().to(torch.float64)
        return torch.softmax(logits, dim=-1)

    def proxy(probabilities: torch.Tensor) -> float:
        if max(target_ids) >= probabilities.numel():
            raise ValueError("target token ID is outside the model vocabulary")
        mass = float(probabilities[target_ids].sum())
        epsilon = float(params["proxy_epsilon"])
        value = math.log((mass + epsilon) / (max(0.0, 1.0 - mass) + epsilon))
        if not math.isfinite(value):
            raise ValueError("contrastive proxy is non-finite")
        return value

    baseline: dict[str, tuple[torch.Tensor, float]] = {}
    with shared_runtime._eval_mode(runtime), torch.inference_mode():
        for source_data in (data, validation_data):
            for record in source_data.records:
                distribution = forward_distribution(source_data, record)
                baseline[str(record["id"])] = (distribution, proxy(distribution))

    def retained(source_data: DatasetResource, class_name: Any) -> list[dict[str, Any]]:
        rows = [
            record
            for record in source_data.records
            if class_value(source_data, record) == class_name
        ]
        if params["filter_by_baseline"]:
            threshold = float(params["filter_threshold"])
            rows = [
                record
                for record in rows
                if (
                    baseline[str(record["id"])][1] > threshold
                    if class_name == positive
                    else baseline[str(record["id"])][1] < threshold
                )
            ]
        if not rows:
            raise ValueError("contrastive classes are missing after baseline filtering")
        return rows

    train_positive, train_negative = retained(data, positive), retained(data, negative)
    validation_positive = retained(validation_data, positive)
    validation_negative = retained(validation_data, negative)
    offsets = [int(offset) for offset in params["token_offsets_from_end"]]
    rows = _capture_vectors(
        ctx,
        inputs,
        data,
        "layer.input",
        layers,
        positions_from_end=offsets,
    )
    by_coordinate = {(str(row["record_id"]), int(row["layer"])): row for row in rows}
    nuisance_by_coordinate: dict[tuple[str, int], dict[str, Any]] = {}
    if params.get("orthogonalization") in {
        "project_out_nuisance",
        "per_candidate_projection",
    }:
        nuisance_data = _data(inputs, "nuisance_train_data")
        nuisance_rows = _capture_vectors(
            ctx,
            inputs,
            nuisance_data,
            "layer.input",
            layers,
            positions_from_end=offsets,
        )
        nuisance_by_coordinate = {
            (str(row["record_id"]), int(row["layer"])): row for row in nuisance_rows
        }
    candidates: list[dict[str, Any]] = []
    for offset_index, offset in enumerate(offsets):
        for layer in layers:
            pos = [
                by_coordinate[(str(record["id"]), layer)]["vectors"][offset_index]
                for record in train_positive
            ]
            neg = [
                by_coordinate[(str(record["id"]), layer)]["vectors"][offset_index]
                for record in train_negative
            ]
            direction = torch.stack(pos).to(torch.float64).mean(0) - torch.stack(neg).to(
                torch.float64
            ).mean(0)
            raw_norm = float(direction.norm())
            if not math.isfinite(raw_norm) or not torch.isfinite(direction).all():
                raise ValueError("contrastive candidate direction is non-finite")
            if raw_norm == 0.0:
                candidates.append(
                    {
                        "layer": layer,
                        "token_offset_from_end": int(offset),
                        "direction_norm": raw_norm,
                        "bypass_score": 0.0,
                        "induce_score": 0.0,
                        "kl_score": 0.0,
                        "eligible": False,
                        "exclusion_reasons": ["degenerate_direction"],
                    }
                )
                continue
            if params.get("orthogonalization") in {
                "project_out_nuisance",
                "per_candidate_projection",
            }:
                nuisance_data = _data(inputs, "nuisance_train_data")
                npv, nnv = params["nuisance_positive_value"], params["nuisance_negative_value"]
                nuisance_pos = [
                    nuisance_by_coordinate[(str(record["id"]), layer)]["vectors"][offset_index]
                    for record in nuisance_data.records
                    if npv in record.get("_groups", {}).values()
                ]
                nuisance_neg = [
                    nuisance_by_coordinate[(str(record["id"]), layer)]["vectors"][offset_index]
                    for record in nuisance_data.records
                    if nnv in record.get("_groups", {}).values()
                ]
                if not nuisance_pos or not nuisance_neg:
                    raise ValueError("nuisance contrastive classes are missing")
                nuisance = torch.stack(nuisance_pos).to(torch.float64).mean(0) - torch.stack(
                    nuisance_neg
                ).to(torch.float64).mean(0)
                denom = float(nuisance.dot(nuisance)) + float(params["proxy_epsilon"])
                direction = (
                    direction
                    - float(params["orthogonalization_lambda"])
                    * direction.dot(nuisance)
                    / denom
                    * nuisance
                )
            norm = float(direction.norm())
            if not math.isfinite(norm):
                raise ValueError("orthogonalized contrastive direction is non-finite")
            if norm == 0.0:
                candidates.append(
                    {
                        "layer": layer,
                        "token_offset_from_end": int(offset),
                        "direction_norm": raw_norm,
                        "bypass_score": 0.0,
                        "induce_score": 0.0,
                        "kl_score": 0.0,
                        "eligible": False,
                        "exclusion_reasons": ["degenerate_direction"],
                    }
                )
                continue
            if params.get("normalize_orthogonalized"):
                direction = direction / norm
            unit = direction / direction.norm()

            def project(value: torch.Tensor, *, unit: torch.Tensor = unit) -> torch.Tensor:
                vector = unit.to(device=value.device, dtype=value.dtype)
                return value - (value @ vector).unsqueeze(-1) * vector

            def projection_contexts() -> list[Any]:
                return [
                    runtime.replace(ModelCoordinate(component, target_layer), project)
                    for target_layer in range(runtime.num_layers)
                    for component in (
                        ModelComponent.LAYER_INPUT,
                        ModelComponent.ATTENTION_OUTPUT,
                        ModelComponent.MLP_OUTPUT,
                    )
                ]

            bypass_values: list[float] = []
            kl_values: list[float] = []
            induce_values: list[float] = []

            def add(value: torch.Tensor, *, direction: torch.Tensor = direction) -> torch.Tensor:
                vector = direction.to(device=value.device, dtype=value.dtype)
                return value + vector

            with shared_runtime._eval_mode(runtime), torch.inference_mode():
                for record in validation_positive:
                    distribution = forward_distribution(
                        validation_data, record, projection_contexts()
                    )
                    bypass_values.append(proxy(distribution))
                for record in validation_negative:
                    projected = forward_distribution(validation_data, record, projection_contexts())
                    base = baseline[str(record["id"])][0]
                    epsilon = float(params["kl_epsilon"])
                    kl = float(
                        (base * (torch.log(base + epsilon) - torch.log(projected + epsilon))).sum()
                    )
                    if not math.isfinite(kl):
                        raise ValueError("projection KL is non-finite")
                    kl_values.append(kl)
                    induced = forward_distribution(
                        validation_data,
                        record,
                        [runtime.replace(ModelCoordinate(ModelComponent.LAYER_INPUT, layer), add)],
                    )
                    induce_values.append(proxy(induced))
            bypass_score = sum(bypass_values) / len(bypass_values)
            induce_score = sum(induce_values) / len(induce_values)
            kl_score = sum(kl_values) / len(kl_values)
            reasons = []
            minimum_induce = params.get("min_induce_score")
            configured_maximum_kl = params.get("max_kl")
            maximum_kl = 0.1 if configured_maximum_kl is None else float(configured_maximum_kl)
            if minimum_induce is not None and induce_score < float(minimum_induce):
                reasons.append("induce_threshold")
            if kl_score > maximum_kl:
                reasons.append("kl_threshold")
            layer_limit = math.floor(
                float(params["max_source_layer_fraction"]) * runtime.num_layers
            )
            if layer >= layer_limit:
                reasons.append("source_layer")
            candidates.append(
                {
                    "layer": layer,
                    "token_offset_from_end": int(offset),
                    "direction_norm": raw_norm,
                    "values": direction,
                    "bypass_score": bypass_score,
                    "induce_score": induce_score,
                    "kl_score": kl_score,
                    "eligible": not reasons,
                    "exclusion_reasons": reasons,
                }
            )
    eligible = [item for item in candidates if item["eligible"]]
    if not eligible:
        raise ValueError("no contrastive direction candidate satisfies causal thresholds")
    chosen = min(
        eligible,
        key=lambda item: (
            item["bypass_score"],
            item["token_offset_from_end"],
            item["layer"],
        ),
    )
    chosen_values = chosen["values"]
    payload = _direction_payload(
        chosen_values,
        ctx=ctx,
        model=runtime.handle,
        component="layer.input",
        layer=chosen["layer"],
        provenance={
            "kind": "contrastive_mean_causal_selection",
            "train_data_fingerprint": data.fingerprint,
            "validation_data_fingerprint": validation_data.fingerprint,
            "target_token_set_fingerprint": getattr(target_input, "fingerprint", None),
            "positive_value": positive,
            "negative_value": negative,
            "source_token": {
                "coordinate": "offset_from_end",
                "offset": chosen["token_offset_from_end"],
            },
        },
    )
    evaluations = []
    for item in candidates:
        evaluations.append({key: value for key, value in item.items() if key != "values"})
        evaluations[-1]["selected"] = item is chosen
    return {
        "direction": _artifact(
            "ResidualDirection",
            payload,
            step_id,
            "select_contrastive_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
        "evaluations": _artifact(
            "DirectionCandidateTable",
            {
                "rows": evaluations,
                "retained_counts": {
                    "train_positive": len(train_positive),
                    "train_negative": len(train_negative),
                    "validation_positive": len(validation_positive),
                    "validation_negative": len(validation_negative),
                },
                "baseline_scores": {
                    "validation_positive": sum(
                        baseline[str(record["id"])][1] for record in validation_positive
                    )
                    / len(validation_positive),
                    "validation_negative": sum(
                        baseline[str(record["id"])][1] for record in validation_negative
                    )
                    / len(validation_negative),
                },
            },
            step_id,
            "select_contrastive_direction",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
    }
