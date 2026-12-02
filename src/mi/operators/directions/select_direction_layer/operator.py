from __future__ import annotations

import math
from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def select_direction_layer(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    direction_input, evaluation_input = inputs["directions"], inputs["evaluations"]
    direction_payload = _payload(direction_input)
    directions = direction_payload["directions"]
    evaluations = _payload(inputs["evaluations"])
    rows = evaluations.get("rows", evaluations) if isinstance(evaluations, dict) else evaluations
    left_model = getattr(direction_input, "model_fingerprint", None)
    right_model = getattr(evaluation_input, "model_fingerprint", None)
    if left_model and right_model and left_model != right_model:
        raise ValueError("direction/evaluation model fingerprints do not match")
    expected_set = direction_payload.get("direction_set_fingerprint")
    observed_set = (
        evaluations.get("direction_set_fingerprint") if isinstance(evaluations, dict) else None
    )
    if expected_set and observed_set and expected_set != observed_set:
        raise ValueError("direction-set fingerprints do not match")
    direction_layers = [int(item["layer"]) for item in directions]
    if len(direction_layers) != len(set(direction_layers)):
        raise ValueError("direction set contains duplicate layers")
    selected_rows: dict[int, dict[str, Any]] = {}
    scores: dict[int, float] = {}
    for layer in direction_layers:
        matches = [
            row
            for row in rows
            if int(row["layer"]) == layer
            and float(row.get("strength")) == float(params["strength"])
        ]
        if len(matches) != 1:
            raise ValueError("each direction layer requires exactly one evaluation row")
        row = matches[0]
        objective = float(row.get(params["objective"], row.get("score", math.nan)))
        coherence = float(row.get("coherence_mean", math.nan))
        if not math.isfinite(objective) or not math.isfinite(coherence):
            raise ValueError("direction evaluation metrics must be finite")
        if int(row.get("sample_count", 0)) <= 0:
            raise ValueError("direction evaluation sample_count must be positive")
        selected_rows[layer] = row
        scores[layer] = objective
    eligible = [
        direction
        for direction in directions
        if float(selected_rows[int(direction["layer"])]["coherence_mean"])
        >= float(params["minimum_coherence"])
    ]
    if not eligible:
        raise ValueError("no direction layer satisfies minimum_coherence")
    reverse_layer = params["tie_break"] == "higher_layer"
    selected = sorted(
        eligible,
        key=lambda item: (
            -scores[int(item["layer"])],
            -int(item["layer"]) if reverse_layer else int(item["layer"]),
        ),
    )[0]
    report = {
        "rows": [
            {
                "layer": int(item["layer"]),
                "score": scores.get(int(item["layer"])),
                "coherence": float(selected_rows[int(item["layer"])]["coherence_mean"]),
                "eligible": item in eligible,
                "selected": item is selected,
            }
            for item in directions
        ]
    }
    return {
        "direction": _artifact("ResidualDirection", selected, step_id, "select_direction_layer"),
        "report": _artifact("DirectionSelectionReport", report, step_id, "select_direction_layer"),
    }
