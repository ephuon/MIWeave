import pytest

from mi.core.artifacts import Artifact
from mi.operators.paper import (
    knowledge_neurons_refine,
)


def _persistent_high_count_refinement(
    *, initial_share: float, share_step: float, max_iterations: int
) -> dict[str, Artifact]:
    selections = {
        "group_dimensions": ["fact_id", "relation"],
        "records": [
            {
                "record_id": f"prompt-{index}",
                "group_values": {"fact_id": "fact", "relation": "relation"},
                "layers": {"0": list(range(6))},
            }
            for index in range(3)
        ],
    }
    return knowledge_neurons_refine(
        None,  # type: ignore[arg-type]
        {"selections": selections},
        {
            "fact_group": "fact_id",
            "relation_group": "relation",
            "initial_share": initial_share,
            "share_step": share_step,
            "target_mean_min": 2,
            "target_mean_max": 5,
            "max_iterations": max_iterations,
            "min_prompt_occurrences": 1,
            "relation_share": 0.1,
        },
        "refine",
    )


def test_knowledge_neuron_refinement_stops_at_iteration_limit() -> None:
    outputs = _persistent_high_count_refinement(
        initial_share=0.7, share_step=0.05, max_iterations=6
    )
    report = outputs["report"].payload["relations"][0]

    assert report["converged"] is False
    assert report["iterations"] == 6
    assert report["final_share"] == pytest.approx(0.95)
    assert report["mean_neuron_count"] == 6


def test_knowledge_neuron_refinement_accepts_rounded_unit_share() -> None:
    outputs = _persistent_high_count_refinement(
        initial_share=0.7, share_step=0.05, max_iterations=7
    )
    report = outputs["report"].payload["relations"][0]

    assert report["converged"] is False
    assert report["iterations"] == 7
    assert report["final_share"] == 1.0


def test_knowledge_neuron_refinement_rejects_true_share_overflow() -> None:
    with pytest.raises(ValueError, match=r"share iteration leaves \(0, 1\]"):
        _persistent_high_count_refinement(initial_share=0.9, share_step=0.2, max_iterations=2)


@pytest.mark.parametrize("invalid", ["missing_group", "conflicting_relation"])
def test_refinement_rejects_ambiguous_grouping_without_mutating_input(invalid):
    from copy import deepcopy

    source = {
        "group_dimensions": ["fact", "relation"],
        "records": [
            {"group_values": {"fact": "a", "relation": "r"}, "layers": {"0": [1]}},
            {"group_values": {"fact": "a", "relation": "s"}, "layers": {"0": [1]}},
        ],
    }
    if invalid == "missing_group":
        source["group_dimensions"] = ["fact"]
    before = deepcopy(source)
    message = "group is absent" if invalid == "missing_group" else "multiple relations"
    with pytest.raises(ValueError, match=message):
        knowledge_neurons_refine(
            None,
            {"selections": source},
            {
                "fact_group": "fact",
                "relation_group": "relation",
            },
            "refine",
        )
    assert source == before


def test_refinement_preserves_group_order_and_input_without_runtime():
    from copy import deepcopy

    source = {
        "group_dimensions": ["fact", "relation"],
        "records": [
            {"group_values": {"fact": "b", "relation": "s"}, "layers": {"1": [3, 1]}},
            {"group_values": {"fact": "a", "relation": "r"}, "layers": {"0": [2]}},
        ],
    }
    before = deepcopy(source)
    outputs = knowledge_neurons_refine(
        None,
        {"selections": source},
        {
            "fact_group": "fact",
            "relation_group": "relation",
            "min_prompt_occurrences": 1,
            "target_mean_min": 1,
            "target_mean_max": 2,
        },
        "refine",
    )
    assert source == before
    assert outputs["selection"].payload == {
        "group_dimension": "fact",
        "groups": {"b": {"1": [1, 3]}, "a": {"0": [2]}},
    }
    assert outputs["relation_selection"].payload == {
        "group_dimension": "relation",
        "groups": {"s": {"1": [1, 3]}, "r": {"0": [2]}},
    }
    reports = outputs["report"].payload["relations"]
    assert [row["relation_value"] for row in reports] == ["s", "r"]
    assert all(row["converged"] and row["iterations"] == 1 for row in reports)
