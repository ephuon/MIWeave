from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


def test_masked_target_layout_fix_has_scoped_cache_versions() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)

    expected = {
        "attribute_units": "paper-attribute-units-layout-v1",
        "attribute_select_units": "paper-attribute-select-units-diagnostics-v3",
        "score_targets": "paper-score-targets-layout-v1",
    }
    for name, version in expected.items():
        definition = registry.get(name)
        assert definition is not None
        assert definition.implementation_version == version

    unrelated = {
        "dola.decode": "paper-dola-paper-dtype-projection-v8",
        "knowledge_neurons.refine": "paper-model-runtime-v6",
    }
    for name, version in unrelated.items():
        definition = registry.get(name)
        assert definition is not None
        assert definition.implementation_version == version
