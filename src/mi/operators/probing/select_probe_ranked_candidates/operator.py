from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def select_probe_ranked_candidates(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    prediction_input = inputs["predictions"]
    payload = _payload(prediction_input)
    predictions = payload.get("rows", [])
    candidates = _data(inputs, "candidates")
    fingerprints = getattr(prediction_input, "data_fingerprints", [])
    domain_fields = {
        "prediction_data_fingerprint",
        "prediction_record_ids",
        "prediction_record_fingerprints",
    }
    if domain_fields & payload.keys():
        if not domain_fields <= payload.keys():
            raise ValueError("probe prediction data domain metadata is incomplete")
        if payload["prediction_data_fingerprint"] != candidates.fingerprint:
            raise ValueError("probe prediction data fingerprint does not match candidates")
        if payload["prediction_record_ids"] != [record["id"] for record in candidates.records]:
            raise ValueError("probe prediction data domain record order does not match candidates")
        actual = {str(record["id"]): stable_digest(record) for record in candidates.records}
        if payload["prediction_record_fingerprints"] != actual:
            raise ValueError("probe prediction data domain record contents do not match candidates")
    elif fingerprints and fingerprints != [candidates.fingerprint]:
        raise ValueError("probe prediction data fingerprint does not match candidates")
    candidate_by_id = {str(record["id"]): record for record in candidates.records}
    if len(candidate_by_id) != len(candidates.records):
        raise ValueError("candidates contain duplicate record IDs")
    prediction_ids = [str(row["record_id"]) for row in predictions]
    if len(prediction_ids) != len(set(prediction_ids)):
        raise ValueError("probe predictions contain duplicate record IDs")
    if set(prediction_ids) != set(candidate_by_id):
        raise ValueError("probe predictions and candidates have different record sets")
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    group_order: list[Any] = []
    candidate_order: dict[str, int] = {}
    for order, prediction in enumerate(predictions):
        record_id = str(prediction["record_id"])
        if record_id not in candidate_by_id:
            raise ValueError("prediction record is absent from candidates")
        record = candidate_by_id[record_id]
        groups = record.get("_groups", {})
        group = groups.get(params["group_by"], record.get(params["group_by"]))
        if group is None:
            raise ValueError("candidate group_by field is missing")
        if group not in group_order:
            group_order.append(group)
        if params.get("candidate_id_field") not in record:
            raise ValueError("candidate_id_field is missing")
        candidate_order[record_id] = order
        if params.get("eligibility_field") and not bool(record.get(params["eligibility_field"])):
            continue
        probabilities = prediction.get("probabilities", prediction.get("probability", {}))
        if isinstance(probabilities, dict):
            sentinel = object()
            raw_probability = probabilities.get(
                str(params["positive_label"]), probabilities.get(params["positive_label"], sentinel)
            )
            if raw_probability is sentinel or raw_probability is None:
                raise ValueError("positive-label probability is missing")
            probability = float(raw_probability)
        else:
            probability = float(probabilities)
        if not math.isfinite(probability):
            raise ValueError("candidate probability must be finite")
        grouped[group].append(
            {
                "record_id": record["id"],
                "candidate_id": record[params["candidate_id_field"]],
                "probability": probability,
                "candidate_order": order,
            }
        )
    rows = []
    for group in group_order:
        values = grouped.get(group, [])
        if not values:
            raise ValueError("candidate group has no eligible rows")
        if params["tie_break"] == "candidate_id_ascending":
            selected = sorted(
                values,
                key=lambda row: (-row["probability"], str(row["candidate_id"])),
            )[0]
        else:
            selected = sorted(
                values,
                key=lambda row: (-row["probability"], row["candidate_order"]),
            )[0]
        rows.append({"group": group, **selected, "eligible_count": len(values)})
    return {
        "selections": _artifact(
            "CandidateSelectionTable",
            {"rows": rows},
            step_id,
            "select_probe_ranked_candidates",
            data=candidates,
        )
    }
