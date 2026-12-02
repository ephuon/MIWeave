"""Offline Ascend smoke matrix for every model-dependent operator.

Set ``MI_REQUIRE_NPU=1`` in the hardware job. In that mode lack of a usable NPU
is a failure; ordinary developer machines receive an explicit skip.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

import mi.runtime.loading as loading_module
from mi.core.executor import execute
from mi.core.validation import load_config
from tests.expansion_helpers import toy_context
from tests.fixtures import attention_heads as head_fixtures
from tests.fixtures import checkpoints, circuits
from tests.fixtures import cross_model as safety
from tests.fixtures import transformers_context as advanced
from tests.integration import test_expansion_transformers_backend as transformers_cases
from tests.integration.operators.evaluation import test_grokking as grokking_tests
from tests.integration.operators.evaluation import (
    test_score_attention_head_perturbations as head_tests,
)
from tests.integration.operators.intervention import (
    test_ablate_attention_projection_heads as ablation_tests,
)
from tests.integration.operators.intervention import (
    test_orthogonalize_residual_writers as writer_tests,
)
from tests.integration.operators.selection import test_select_safety_heads_sahara as sahara_tests
from tests.integration.operators.training import (
    test_finetune_with_direction_intervention as finetune_tests,
)
from tests.integration.operators.training import test_reft as reft_tests
from tests.operator_audit_matrix import NPU_SCENARIOS

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.integration


def _npu_is_usable() -> bool:
    return bool(
        loading_module.is_torch_npu_available()
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    )


@pytest.fixture(autouse=True)
def require_real_npu() -> None:
    if _npu_is_usable():
        return
    if os.environ.get("MI_REQUIRE_NPU") == "1":
        pytest.fail("MI_REQUIRE_NPU=1 but no usable Ascend NPU is available")
    pytest.skip("Ascend NPU is unavailable")


GOLDEN_NPU_CASES = {
    "actadd_transformers": {
        "golden:actadd_transformers",
    },
    "context_transformers": {
        "golden:context_transformers",
    },
    "rome_transformers": {
        "golden:rome_transformers",
    },
    "memit": {"golden:memit"},
    "dola": {"golden:dola"},
    "knowledge_neurons": {
        "golden:knowledge_neurons",
    },
    "sneuron": {"golden:sneuron"},
    "causal_tracing": {"golden:causal_tracing"},
    "acdc_transformer_lens": {"transformer_lens:acdc"},
}


@pytest.mark.parametrize("name", sorted(GOLDEN_NPU_CASES))
def test_golden_dag_runs_on_real_npu(name: str, tmp_path: Path) -> None:
    path = ROOT / "tests" / "golden" / f"{name}.yaml"
    config, issues = load_config(path)
    assert not issues and config is not None
    config.environment.runtime.device = "npu"
    config.environment.runtime.cache_dir = str(tmp_path / "cache")
    config.environment.runtime.output_dir = str(tmp_path / "runs")
    result = execute(config, config_path=path)
    assert result.outputs


def test_fused_knowledge_selection_runs_on_real_npu(tmp_path: Path) -> None:
    path = ROOT / "tests" / "golden" / "knowledge_neurons.yaml"
    config, issues = load_config(path)
    assert not issues and config is not None
    config.environment.runtime.device = "npu"
    config.environment.runtime.cache_dir = str(tmp_path / "cache")
    config.environment.runtime.output_dir = str(tmp_path / "runs")
    config.steps = config.steps[:2]
    config.outputs = ["$steps.select.selection"]
    reference = execute(config, config_path=path).outputs["$steps.select.selection"].payload
    config.steps = config.steps[:1]
    config.steps[0].operator = "attribute_select_units"
    config.steps[0].params["threshold_ratio"] = 0.2
    config.outputs = ["$steps.attribute.selection"]
    result = execute(config, config_path=path)
    selection = result.outputs["$steps.attribute.selection"].payload
    assert selection == reference
    assert any(record["layers"] for record in selection["records"])


def test_cross_model_safety_neuron_dag_runs_on_real_npu(tmp_path: Path) -> None:
    config = safety._config(tmp_path)
    config.environment.runtime.device = "npu"
    result = execute(config, config_path=tmp_path / "npu-safety.yaml")
    assert result.outputs["$steps.select.selection"].payload["layers"]
    assert result.outputs["$steps.patch.generations"].payload["rows"]


def _expansion_cases() -> list[tuple[str, Callable[[Any], None]]]:
    cases = list(transformers_cases.OBSERVATION_CASES)
    cases.extend(transformers_cases.GENERATION_CASES)
    cases.extend(
        [
            ("reft", reft_tests.test_reft_reports_finite_loss_and_frozen_base),
            (
                "orthogonalize",
                writer_tests.test_orthogonalize_uses_adapter_writer_inventory_and_preserves_base,
            ),
            ("head-perturbations", head_tests.test_attention_head_all_enumerates_adapter_inventory),
            (
                "attention-ablation",
                lambda context: (
                    ablation_tests.test_attention_projection_ablation_edits_only_derived_copy(
                        context, "zero"
                    )
                ),
            ),
            (
                "lora-finetune",
                finetune_tests.test_direction_finetune_trains_lora_and_bundle_reloads,
            ),
            ("sahara", _sahara_on_current_runtime),
        ]
    )
    return cases


def _sahara_on_current_runtime(context: Any) -> None:
    result = sahara_tests.select_safety_heads_sahara(
        context,
        {"data": head_fixtures._sahara_data(context)},
        head_fixtures._sahara_params(layers=[0], heads=[0]),
        "npu-sahara",
    )
    assert result["heads"].payload["heads"] == [{"layer": 0, "head": 0}]


EXPANSION_NPU_CASES = _expansion_cases()


@pytest.mark.parametrize(
    "_name,case", EXPANSION_NPU_CASES, ids=[name for name, _ in EXPANSION_NPU_CASES]
)
def test_transformers_operator_runs_on_real_npu(
    _name: str,
    case: Callable[[Any], None],
    tmp_path: Path,
) -> None:
    del _name
    context = toy_context(tmp_path, device="npu")
    context = advanced._tiny_gpt2_context(context, heads=2, layers=2, device="npu")
    case(context)
    assert all(parameter.device.type == "npu" for parameter in context.model.model.parameters())


def test_transformers_checkpoint_restore_runs_on_real_npu(tmp_path: Path) -> None:
    context = toy_context(tmp_path, device="npu")
    context = advanced._tiny_gpt2_context(context, heads=2, layers=2, device="npu")
    grokking_tests.test_checkpoint_series_loads_real_states_and_restores_base(context, tmp_path)


def test_transformer_lens_eap_runs_on_real_npu(tmp_path: Path) -> None:
    context = toy_context(tmp_path, device="npu")
    circuits._run_eap_on_tiny_transformer_lens(context, device="npu")


def test_transformer_lens_checkpoint_restore_runs_on_real_npu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_double = torch.Tensor.double

    def cpu_only_double(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        assert tensor.device.type == "cpu", "move to CPU before requesting float64"
        return original_double(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "double", cpu_only_double)
    context = toy_context(tmp_path, device="npu")
    checkpoints._run_checkpoint_series_on_tiny_transformer_lens(context, tmp_path, device="npu")


# Static contract exported for CPU-only CI: every claimed hardware scenario is
# attached to a collected test above even when those tests are skipped locally.
def test_h_neurons_fixed_source_on_real_npu(tmp_path):
    from tests.integration.test_fixed_source_l3 import run_h_neurons_case

    run_h_neurons_case(tmp_path, "npu")


def test_cooccurrence_fixed_source_on_real_npu(tmp_path, monkeypatch):
    from tests.integration.test_fixed_source_l3 import run_cooccurrence_case

    run_cooccurrence_case(tmp_path, monkeypatch, "npu")


EXECUTED_NPU_SCENARIOS = frozenset(
    {
        *(scenario for values in GOLDEN_NPU_CASES.values() for scenario in values),
        "golden:knowledge_neurons-fused",
        "toy:safety-neuron",
        "transformer_lens:eap",
        "transformer_lens:checkpoint-series",
        "transformers:h-neurons-fixed-source",
        "transformers:cooccurrence-fixed-source",
        "transformers:activation-outliers",
        "transformers:attention-maps",
        "transformers:vocabulary-projection",
        "transformers:weight-outliers",
        "transformers:cett",
        "transformers:contrastive-mean",
        "transformers:pca-fit",
        "transformers:persona-fit",
        "transformers:centroid-fit",
        "transformers:centroid-score",
        "transformers:direction-projection",
        "transformers:contrastive-select",
        "transformers:activation-replacements",
        "transformers:unit-generation",
        "transformers:conditional-generation",
        "transformers:bounded-generation",
        "transformers:activation-sharpness",
        "transformers:reft",
        "transformers:orthogonalize",
        "transformers:head-perturbations",
        "transformers:attention-ablation",
        "transformers:lora-finetune",
        "transformers:sahara",
    }
)

assert EXECUTED_NPU_SCENARIOS == frozenset(NPU_SCENARIOS.values())
