from __future__ import annotations

from mi.operators.paper import knowledge_neurons_refine
from mi.operators.selection.select_unit_score_contrast.operator import select_unit_score_contrast
from tests.expansion_helpers import artifact, dataset
from tests.fixtures.operator_context import context as _context

context = _context


def test_select_unit_score_contrast_composes_with_knowledge_refinement(context) -> None:
    records = [
        {
            "id": f"p{index}",
            "input": f"prompt {index}",
            "target": "left",
            "_groups": {"fact_id": "bag-0", "relation": "gender"},
        }
        for index in range(3)
    ]
    left_data = dataset(context, records)
    right_data = dataset(
        context,
        [{**record, "target": "right"} for record in reversed(records)],
    )
    group_config = left_data.config.model_copy(
        update={"groups": {"fact_id": "fact_id", "relation": "relation"}}
    )
    left_data.config = group_config
    right_data.config = group_config
    left_rows = [
        {"record_id": record["id"], "layers": {"0": [3.0, 1.0]}}
        for record in records
    ]
    right_rows = [
        {"record_id": record["id"], "layers": {"0": [1.0, 0.8]}}
        for record in reversed(records)
    ]
    left = artifact(
        "UnitScores",
        {"records": left_rows},
        data_fingerprints=[left_data.fingerprint],
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
    )
    right = artifact(
        "UnitScores",
        {"records": right_rows},
        data_fingerprints=[right_data.fingerprint],
        model_fingerprint="model",
        tokenizer_fingerprint="tokenizer",
    )
    selection = select_unit_score_contrast(
        context,
        {"left": left, "right": right, "left_data": left_data, "right_data": right_data},
        {"operation": "left_minus_right", "threshold_ratio": 0.2},
        "contrast",
    )["selection"]
    refined = knowledge_neurons_refine(
        context,
        {"selections": selection},
        {
            "fact_group": "fact_id",
            "relation_group": "relation",
            "initial_share": 0.7,
            "share_step": 0.05,
            "target_mean_min": 1,
            "target_mean_max": 2,
            "max_iterations": 1,
            "min_prompt_occurrences": 3,
            "relation_share": 0.1,
        },
        "refine",
    )
    assert refined["selection"].payload["groups"] == {"bag-0": {"0": [0]}}
    assert refined["report"].payload["relations"][0]["converged"] is True
