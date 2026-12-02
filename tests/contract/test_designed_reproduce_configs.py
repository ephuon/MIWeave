from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from mi.core.errors import ValidationPhase
from mi.core.validation import capability, lifecycle, load_config, preflight, static_validate
from mi.models.coordinates import ModelCapabilities, ModelComponent
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from mi.runtime.loading import RuntimeModelMetadata

ROOT = Path(__file__).parents[2]
REPRODUCE = ROOT / "reproduce"
CONFIG_BY_NAME = {path.name: path for path in REPRODUCE.rglob("*.yaml")}
CANONICAL_EXPANDED_CONFIGS = [
    CONFIG_BY_NAME[name]
    for name in (
        "activation_decoding.yaml",
        "bias_neurons.yaml",
        "caa.yaml",
        "concept_depth.yaml",
        "conditional_activation_steering.yaml",
        "edge_attribution_patching.yaml",
        "false_refusal_mitigation.yaml",
        "grokking_progress_measures.yaml",
        "h_neurons.yaml",
        "harmfulness_refusal_separation.yaml",
        "impact_of_cooccurrence.yaml",
        "knowledge_circuits.yaml",
        "llm_latent_language.yaml",
        "llmsknow.yaml",
        "massive_activations.yaml",
        "persona_vectors.yaml",
        "pyreft_loreft.yaml",
        "refusal_direction.yaml",
        "safety_neuron.yaml",
        "safety_head_attribution.yaml",
        "systematic_outliers.yaml",
    )
]
EXPANDED_CONFIGS = CANONICAL_EXPANDED_CONFIGS + [
    CONFIG_BY_NAME["systematic_outliers_repository_variant.yaml"],
    CONFIG_BY_NAME["eap_ioi_comparison.yaml"],
]

EXPECTED_FIXED_COMMITS = {
    "conditional_activation_steering.yaml": "52be60235ee309b46c49d6d5877f36e20c52e6ab",
    "llmsknow.yaml": "bee3ec5787e72f09ec1603e50e9b64c41fbc6f23",
    "grokking_progress_measures.yaml": "23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1",
    "impact_of_cooccurrence.yaml": "23ddb2cc6e9ec75a9f9e6cd70e37a71452ed7154",
    "h_neurons.yaml": "53aff9e0b4cb6f83d3285cd46006b2e001dae30a",
    "knowledge_circuits.yaml": "7bfad6a9f10ef13e26f28f7f2ea7873e08015abd",
    "persona_vectors.yaml": "b8e0f044fe2410a6fad579f38324f03f13b4e917",
    "harmfulness_refusal_separation.yaml": "eff841e063e5a59b8dbc094060923005393b1c36",
    "false_refusal_mitigation.yaml": "916dcac6fb1c5fcccc9581471370645763c65ce6",
    "systematic_outliers.yaml": "5559abed0cce13875659a8be29dff0f5088cc376",
    "systematic_outliers_repository_variant.yaml": "5559abed0cce13875659a8be29dff0f5088cc376",
    "activation_decoding.yaml": "8ed77567544809dfdbd5e9805e68df18ee47b7a7",
    "safety_head_attribution.yaml": "6203a04628abe16c702d7cb4cbe6cfd3daf8f5d0",
    "safety_neuron.yaml": "6fc81b224e2dc317be612dd63bb196986ffa6417",
}


def test_post_nine_list_has_21_canonical_papers() -> None:
    assert len(CANONICAL_EXPANDED_CONFIGS) == 21
    assert len({path.name for path in CANONICAL_EXPANDED_CONFIGS}) == 21
    assert CONFIG_BY_NAME["safety_neuron.yaml"] in CANONICAL_EXPANDED_CONFIGS
    assert (
        CONFIG_BY_NAME["systematic_outliers_repository_variant.yaml"]
        not in CANONICAL_EXPANDED_CONFIGS
    )


@pytest.mark.parametrize("path", EXPANDED_CONFIGS, ids=lambda path: path.name)
def test_expanded_reproduction_configs_use_the_runtime_registry(path: Path) -> None:
    config, parse_issues = load_config(path)
    assert not parse_issues
    assert config is not None
    assert static_validate(config, build_default_registry(), config_path=path) == []


@pytest.mark.parametrize("path", EXPANDED_CONFIGS, ids=lambda path: path.name)
def test_expanded_reproduction_configs_complete_capability_preflight(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the real preflight/capability rules without downloading paper assets.

    Formal configurations intentionally retain external-pending resource placeholders. The
    resolver shim preserves their complete parsed wire shape while model inspection supplies
    an offline architecture manifest with every additive runtime capability. Operator/backend,
    operation, coordinate and layer checks are still performed by production preflight code.
    """

    config, parse_issues = load_config(path)
    assert not parse_issues
    assert config is not None

    def resolved_without_external_io(
        candidate: Any, *, config_path: Path, check_exists: bool
    ) -> tuple[dict[str, Any], list[Any]]:
        del config_path, check_exists
        return candidate.model_dump(mode="json"), []

    capabilities = ModelCapabilities(
        supported_coordinates=frozenset(ModelComponent),
        supports_intermediate_logits=True,
        supports_kv_cache_intervention=True,
        supports_weight_updates=True,
        supports_mlp_unit_intervention=True,
        supports_attention_capture=True,
        supports_residual_intervention=True,
        supports_residual_writer_inventory=True,
        supports_output_projection=True,
        supports_attention_head_intervention=True,
        supports_checkpoint_restore=True,
        supports_representation_training=True,
    )

    def inspect_offline_manifest(environment: Any) -> RuntimeModelMetadata:
        source = str(environment.model.source).lower()
        family = (
            "transformer_lens_gpt2"
            if environment.model.backend == "transformer_lens"
            else ("bert" if "bert" in source else "llama")
        )
        return RuntimeModelMetadata(family=family, num_layers=256, capabilities=capabilities)

    monkeypatch.setattr(lifecycle, "resolve_config_paths", resolved_without_external_io)
    monkeypatch.setattr(capability, "inspect_model_environment", inspect_offline_manifest)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    result = preflight(
        config,
        registry,
        config_path=path,
        through=ValidationPhase.CAPABILITY,
    )
    assert result.issues == []


@pytest.mark.parametrize("path", EXPANDED_CONFIGS, ids=lambda path: path.name)
def test_expanded_reproduction_configs_are_formal_and_portable(path: Path) -> None:
    assert path.is_file()
    config, issues = load_config(path)
    assert not issues
    assert config is not None
    assert config.environment.runtime.device == "auto"
    if path.name in EXPECTED_FIXED_COMMITS:
        assert EXPECTED_FIXED_COMMITS[path.name] in path.read_text(encoding="utf-8")
