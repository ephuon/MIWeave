from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def select_unit_score_contrast(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    left_input, right_input = inputs["left"], inputs["right"]
    left, right = _payload(left_input), _payload(right_input)
    left_data, right_data = _data(inputs, "left_data"), _data(inputs, "right_data")
    for table, data, side in (
        (left_input, left_data, "left"),
        (right_input, right_data, "right"),
    ):
        fingerprints = getattr(table, "data_fingerprints", [])
        if fingerprints and fingerprints != [data.fingerprint]:
            raise ValueError(f"{side} score/data fingerprint does not match")
    if getattr(left_input, "model_fingerprint", None) != getattr(
        right_input, "model_fingerprint", None
    ):
        raise ValueError("unit score model fingerprints do not match")
    if getattr(left_input, "tokenizer_fingerprint", None) != getattr(
        right_input, "tokenizer_fingerprint", None
    ):
        raise ValueError("unit score tokenizer fingerprints do not match")
    left_records = {str(record["id"]): record for record in left_data.records}
    right_records = {str(record["id"]): record for record in right_data.records}
    if len(left_records) != len(left_data.records) or len(right_records) != len(right_data.records):
        raise ValueError("unit contrast data contains duplicate record IDs")
    if set(left_records) != set(right_records):
        raise ValueError("unit contrast data record sets do not match")
    for record_id in left_records:
        if left_records[record_id].get("input") != right_records[record_id].get("input"):
            raise ValueError("unit contrast paired prompt values do not match")
    def rows(table: dict[str, Any]) -> list[dict[str, Any]]:
        if isinstance(table.get("records"), list):
            return [
                {
                    "record_id": record["record_id"],
                    "layer": int(layer),
                    "neuron": neuron,
                    "score": score,
                }
                for record in table["records"]
                for layer, scores in record["layers"].items()
                for neuron, score in enumerate(scores)
            ]
        # Compatibility for the pre-contract flat fixture shape. Runtime
        # UnitScores produced by attribute_units always use records/layers.
        return list(table.get("rows", []))

    left_rows, right_rows = rows(left), rows(right)

    def key(row: dict[str, Any]) -> tuple[str, int, int]:
        return (
            str(row["record_id"]),
            int(row["layer"]),
            int(row.get("neuron", row.get("feature", 0))),
        )

    left_keys = [key(row) for row in left_rows]
    right_keys = [key(row) for row in right_rows]
    if len(left_keys) != len(set(left_keys)) or len(right_keys) != len(set(right_keys)):
        raise ValueError("unit score table contains duplicate coordinates")
    if set(left_keys) != set(right_keys):
        raise ValueError("unit score tables do not have identical coordinates")
    right_map = {key(row): row for row in right_rows}
    grouped: dict[str, list[tuple[int, int, float]]] = defaultdict(list)
    for row in left_rows:
        coordinate = key(row)
        if coordinate not in right_map:
            raise ValueError("unit score tables do not have identical coordinates")
        left_score = row.get("score", row.get("value"))
        right_score = right_map[coordinate].get("score", right_map[coordinate].get("value"))
        if left_score is None or right_score is None:
            raise ValueError("unit score values must be present and non-null")
        gap = float(left_score) - float(right_score)
        if not math.isfinite(gap):
            raise ValueError("unit score contrast is non-finite")
        grouped[coordinate[0]].append((coordinate[1], coordinate[2], gap))
    records = []
    for source_record in left_data.records:
        record_id = str(source_record["id"])
        values = grouped.get(record_id, [])
        if not values:
            raise ValueError("unit score table is missing a data record")
        maximum = max(item[2] for item in values)
        threshold = float(params["threshold_ratio"]) * maximum
        selected = (
            []
            if maximum < 0
            else [
                {"layer": layer, "neuron": neuron, "gap": gap}
                for layer, neuron, gap in values
                if gap >= threshold
            ]
        )
        ordered = sorted(selected, key=lambda item: (item["layer"], item["neuron"]))
        selected_layers: dict[str, list[int]] = defaultdict(list)
        for item in ordered:
            selected_layers[str(item["layer"])].append(int(item["neuron"]))
        records.append(
            {
                "record_id": record_id,
                "group_values": dict(source_record.get("_groups", {})),
                "layers": dict(selected_layers),
                # Retain the signed gaps and local threshold as audit evidence
                # alongside the canonical Selection coordinates.
                "selected": ordered,
                "threshold": threshold,
            }
        )
    return {
        "selection": _artifact(
            "RecordNeuronSelection",
            {
                "records": records,
                "component": "mlp.post_activation",
                "source_method": "unit_score_contrast",
                "group_dimensions": list(left_data.config.groups),
                "operation": "left_minus_right",
                "source_fingerprints": [
                    getattr(inputs["left"], "fingerprint", None),
                    getattr(inputs["right"], "fingerprint", None),
                ],
                "data_fingerprints": [left_data.fingerprint, right_data.fingerprint],
            },
            step_id,
            "select_unit_score_contrast",
        )
    }
