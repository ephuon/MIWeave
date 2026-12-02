from mi.core.schema import ExperimentConfig
from mi.core.validation import static_validate
from mi.operators.registry import build_default_registry
from tests.contract.test_schema import minimal_config


def test_forward_reference_is_reported() -> None:
    value = minimal_config()
    value["steps"][0]["inputs"]["planlist"] = "$steps.later.planlist"
    value["steps"].append(
        {
            "id": "later",
            "operator": "define_intervention",
            "params": {"mode": "zero"},
        }
    )
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = static_validate(config, build_default_registry())
    assert "MI-REF-002" in {issue.code for issue in issues}


def test_unknown_operator_parameter_is_reported() -> None:
    value = minimal_config()
    value["steps"][0]["params"]["typo"] = True
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = static_validate(config, build_default_registry())
    assert "MI-PARAM-001" in {issue.code for issue in issues}


def test_invalid_top_level_output_is_a_static_issue() -> None:
    value = minimal_config()
    value["outputs"] = ["$steps.generate.missing"]
    config = ExperimentConfig.model_validate(value, strict=True)
    issues = static_validate(config, build_default_registry())
    assert {issue.phase.value for issue in issues} == {"static"}
    assert {issue.code for issue in issues} == {"MI-OUTPUT-002"}
