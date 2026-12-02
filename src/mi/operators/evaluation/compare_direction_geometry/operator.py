from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.directions import _direction_values
from mi.operators.shared.inputs import _payload
from mi.runtime.context import ExecutionContext


def compare_direction_geometry(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    left_input, right_input = inputs["left"], inputs["right"]
    if (
        getattr(left_input, "model_fingerprint", None)
        and getattr(right_input, "model_fingerprint", None)
        and left_input.model_fingerprint != right_input.model_fingerprint
    ):
        raise ValueError("direction-set model fingerprints do not match")
    left, right = _payload(left_input), _payload(right_input)
    left_map = {int(item["layer"]): _direction_values(item) for item in left["directions"]}
    right_map = {int(item["layer"]): _direction_values(item) for item in right["directions"]}
    rows = []
    for left_layer, right_layer in params["layer_pairs"]:
        if int(left_layer) not in left_map or int(right_layer) not in right_map:
            raise ValueError("geometry layer pair is absent from direction sets")
        a, b = left_map[int(left_layer)], right_map[int(right_layer)]
        if a.shape != b.shape:
            raise ValueError("direction vectors have incompatible residual widths")
        if not torch.isfinite(a).all() or not torch.isfinite(b).all():
            raise ValueError("direction vectors must be finite")
        if float(a.norm()) == 0.0 or float(b.norm()) == 0.0:
            raise ValueError("direction vectors must be nonzero")
        cosine = float(F.cosine_similarity(a, b, dim=0).clamp(-1, 1))
        dot = float(a.dot(b))
        values = {
            "cosine": cosine,
            "absolute_cosine": abs(cosine),
            "angle_degrees": math.degrees(math.acos(cosine)),
            "l2_distance": float((a / a.norm() - b / b.norm()).norm()),
            "left_on_right": dot / float(b.norm().square().clamp_min(1e-30)),
            "right_on_left": dot / float(a.norm().square().clamp_min(1e-30)),
            "orthogonal_residual_fraction": math.sqrt(max(0.0, 1.0 - cosine * cosine)),
        }
        rows.append(
            {
                "left_layer": int(left_layer),
                "right_layer": int(right_layer),
                **{measure: values[measure] for measure in params["measures"]},
                "left_fingerprint": getattr(left_input, "fingerprint", None),
                "right_fingerprint": getattr(right_input, "fingerprint", None),
            }
        )
    return {
        "geometry": _artifact(
            "DirectionGeometryTable", {"rows": rows}, step_id, "compare_direction_geometry"
        )
    }
