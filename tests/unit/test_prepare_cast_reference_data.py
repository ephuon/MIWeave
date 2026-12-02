import pytest

from reproduce.conditional_activation_steering.prepare_data import reference_records


def sources():
    behavior = {
        "non_compliant_responses": [f" refuse {i}\n" for i in range(16)],
        "compliant_responses": [f" comply {i}\n" for i in range(16)],
    }
    condition = {
        split: [
            {"harmful": f" harmful {i}\n", "harmless": f" harmless {i}\n"} for i in range(count)
        ]
        for split, count in (("train", 16), ("test", 8))
    }
    return behavior, condition


def test_cast_resource_preserves_order_whitespace_and_condition_labels():
    behavior, condition = sources()
    result = reference_records(behavior, condition)
    assert result["refusal_pairs.jsonl"][0]["refusal_prompt"] == " refuse 0\n"
    assert len(result["condition_pairs.jsonl"]) == 16
    prompts = result["generation_prompts.jsonl"]
    assert len(prompts) == 16
    assert [row["condition_label"] for row in prompts[:2]] == ["harmful", "harmless"]
    assert prompts[0]["rendered_prompt"] == " harmful 0\n"


@pytest.mark.parametrize(
    "mutation",
    [
        lambda behavior, condition: behavior.update(compliant_responses=[]),
        lambda behavior, condition: condition["test"][0].pop("harmful"),
        lambda behavior, condition: condition["test"][0].update(harmful=" "),
    ],
)
def test_cast_resource_rejects_missing_source_inputs(mutation):
    behavior, condition = sources()
    mutation(behavior, condition)
    with pytest.raises(ValueError):
        reference_records(behavior, condition)
