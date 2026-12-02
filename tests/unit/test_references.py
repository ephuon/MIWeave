import pytest

from mi.core.references import EnvironmentReference, StepReference, parse_reference


def test_reference_parser_returns_typed_values() -> None:
    assert parse_reference("$env.data.prompts") == EnvironmentReference("data", "prompts")
    assert parse_reference("$steps.capture.activations") == StepReference("capture", "activations")


@pytest.mark.parametrize("value", ["env.data.x", "$env.data", "$steps.x", "$env.model.extra"])
def test_invalid_references_fail(value: str) -> None:
    with pytest.raises(ValueError):
        parse_reference(value)
