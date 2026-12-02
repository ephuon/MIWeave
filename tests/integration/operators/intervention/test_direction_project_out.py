from __future__ import annotations

import math

import pytest
import torch

from mi.operators.intervention.direction_project_out.operator import (
    direction_project_out,
)
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import interventions
from mi.operators.shared import runtime as shared_runtime
from tests.fixtures.direction_interventions import _direction
from tests.fixtures.generation import context as _context

context = _context


def test_direction_project_out_builds_one_canonical_multicomponent_plan(context) -> None:
    result = direction_project_out(
        context,
        {"direction": _direction(context)},
        {
            "layers": [0, 2],
            "components": ["layer.input", "layer.output"],
            "schedule": "all_generation_steps",
        },
        "project",
    )["planlist"].payload
    assert len(result["items"]) == 1
    plan = result["items"][0]["plan"]
    assert plan["target"] == {
        "components": ["layer.input", "layer.output"],
        "layers": [0, 2],
        "tokens": "all_valid",
    }
    assert plan["action"] == "project_out"


def test_direction_project_out_is_scale_invariant_at_runtime(context) -> None:
    data = context.datasets["records"]
    plans = []
    for scale in (1.0, 7.0):
        artifact_plan = direction_project_out(
            context,
            {"direction": _direction(context, [scale] * 16)},
            {"layers": [0], "components": ["layer.input"], "schedule": "forward"},
            f"project-{scale}",
        )["planlist"]
        plans.append(interventions._plans({"planlist": artifact_plan}))
    runtime = shared_runtime._runtime(context, {})
    layout = shared_capture._record_layout(data, data.records[0])
    ids, mask = shared_capture._layout_tensors(runtime, layout)
    outputs = [
        interventions._forward_with_plans(runtime, ids, mask, value).logits for value in plans
    ]
    assert torch.allclose(outputs[0], outputs[1])


@pytest.mark.parametrize("values, message", [([0.0] * 16, "nonzero"), ([math.nan] * 16, "finite")])
def test_direction_project_out_rejects_invalid_directions(context, values, message) -> None:
    with pytest.raises(ValueError, match=message):
        direction_project_out(
            context,
            {"direction": _direction(context, values)},
            {"layers": [0], "components": ["layer.input"], "schedule": "forward"},
            "bad",
        )
