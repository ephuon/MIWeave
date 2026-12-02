from pathlib import Path

import pytest

from mi.core.artifacts import Artifact
from tests.expansion_helpers import artifact, toy_context


@pytest.fixture
def context(tmp_path: Path):
    return toy_context(tmp_path, [{"id": "a", "input": "alpha beta gamma", "label": "positive"}])


def _generation_params(**overrides):
    return {
        "strategy": "greedy",
        "max_new_tokens": 4,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "num_return_sequences": 1,
        "stop": [],
        **overrides,
    }


def _unit_plan(context, *, schedule: str = "all_generation_steps") -> Artifact:
    payload = {
        "group_dimension": None,
        "items": [
            {
                "group_value": None,
                "plan": {
                    "kind": "unit",
                    "is_noop": False,
                    "target": {"component": "layer.input", "layers": {"0": list(range(16))}},
                    "action": "zero",
                    "factor": None,
                    "tokens": "all_valid",
                    "schedule": schedule,
                },
            }
        ],
    }
    payload["planlist_fingerprint"] = "unit-plan"
    return artifact("InterventionPlanList", payload)
