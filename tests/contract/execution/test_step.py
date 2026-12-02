
import pytest

from mi.core.artifacts import (
    ArtifactProvenance,
)
from mi.core.errors import MIError
from mi.core.execution.step import (
    _validate_step_outputs,
)
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


def test_required_operator_output_is_enforced() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("generate_text")
    assert definition is not None
    with pytest.raises(MIError) as caught:
        _validate_step_outputs(
            {},
            definition=definition,
            step_id="generate",
            operator="generate_text",
            provenance=ArtifactProvenance(),
        )
    assert {issue.code for issue in caught.value.issues} == {"MI-OUTPUT-003"}
