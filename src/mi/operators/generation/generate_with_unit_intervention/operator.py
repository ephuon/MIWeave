from __future__ import annotations

from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.generation.generate_text import operator as common
from mi.runtime.context import ExecutionContext


def generate_with_unit_intervention(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    plans = common._plans(inputs)
    if not plans:
        # Baseline generation is intentionally supported for paired validation.
        pass
    for plan in plans:
        if plan.get("kind") != "unit":
            raise ValueError("generate_with_unit_intervention requires unit plans")
        if plan.get("schedule") not in {
            "prompt_only",
            "decode_only",
            "all_generation_steps",
        }:
            raise ValueError("unit generation plan has an invalid schedule")
    generation_params = {**params, "frequency_penalty": 0.0, "stop_on_eos": True}
    generation_params.pop("repetition_penalty", None)
    generation_params.pop("stop", None)
    outputs = common.generate_text(ctx, inputs, generation_params, step_id)
    for artifact in outputs.values():
        artifact.producer_operator = "generate_with_unit_intervention"
    return outputs
