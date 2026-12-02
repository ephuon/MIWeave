import pytest

from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


@pytest.mark.parametrize(
    ("operator", "expected_version"),
    [
        ("rome.compute_update", "paper-rome-diagnostics-v9"),
        (
            "memit.compute_updates",
            "paper-memit-repository-batched-representations-v11",
        ),
        ("acdc.discover_circuit", "paper-acdc-repository-semantics-v8"),
        ("causal_tracing.run", "paper-causal-tracing-offsets-v6"),
    ],
)
def test_layout_sensitive_paper_operators_invalidate_old_step_cache(
    operator: str,
    expected_version: str,
) -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)

    definition = registry.get(operator)
    assert definition is not None
    assert definition.implementation_version == expected_version


def test_dola_diagnostics_invalidate_the_previous_step_cache() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)

    definition = registry.get("dola.decode")
    assert definition is not None
    assert definition.implementation_version == "paper-dola-paper-dtype-projection-v8"
