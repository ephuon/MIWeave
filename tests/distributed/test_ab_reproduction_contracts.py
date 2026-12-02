from __future__ import annotations

from pathlib import Path

import pytest

from mi.core.schema import ExperimentConfig
from mi.core.validation import load_config, static_validate
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry

AB_CONFIGS = (
    "context_knowledge_preliminary.yaml",
    "context_knowledge_probing.yaml",
    "context_knowledge_probing_last_token.yaml",
    "activation_decoding.yaml",
    "dola.yaml",
    "rome_causal_tracing.yaml",
    "systematic_outliers.yaml",
    "systematic_outliers_repository_variant.yaml",
    "llm_latent_language.yaml",
    "massive_activations.yaml",
    "activation_additions.yaml",
    "concept_depth.yaml",
    "concept_depth_repository_variant.yaml",
    "llmsknow.yaml",
    "caa.yaml",
    "conditional_activation_steering.yaml",
    "harmfulness_refusal_separation.yaml",
    "false_refusal_mitigation.yaml",
    "refusal_direction.yaml",
    "bias_neurons.yaml",
    "knowledge_neurons.yaml",
    "h_neurons.yaml",
    "language_specific_neurons.yaml",
    "safety_neuron.yaml",
    "sneuron_tst.yaml",
    "edge_attribution_patching.yaml",
    "grokking_progress_measures.yaml",
    "memit_mass_edit.yaml",
)


@pytest.mark.parametrize("filename", AB_CONFIGS, ids=lambda value: Path(value).stem)
def test_ab_yaml_declares_every_distributed_operator_strategy(filename: str) -> None:
    path = next((Path(__file__).parents[2] / "reproduce").rglob(filename))
    config, parse_issues = load_config(path)
    assert not parse_issues
    assert config is not None
    value = config.model_dump(mode="json")
    value["environment"]["runtime"]["device"] = "cpu"
    value["environment"]["runtime"]["parallel"] = {
        "mode": "data_parallel",
        "devices": ["cpu:0", "cpu:1"],
    }
    distributed = ExperimentConfig.model_validate(value, strict=True)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    issues = static_validate(distributed, registry, config_path=path)
    assert not [issue for issue in issues if issue.code == "MI-PARALLEL-001"]
