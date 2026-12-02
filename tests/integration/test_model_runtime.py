from pathlib import Path

import pytest
import torch
import yaml

import mi.runtime.loading as loading_module
from mi.core.executor import build_context
from mi.core.schema import ExperimentConfig
from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.runtime.loading import load_model_runtime
from tests.fixtures.loading import _environment

transformers = pytest.importorskip("transformers")


@pytest.mark.integration
@pytest.mark.skipif(
    not loading_module.is_torch_npu_available(), reason="Ascend torch_npu is unavailable"
)
@pytest.mark.parametrize(
    "source",
    [
        "builtin://tiny-gpt2",
        "builtin://tiny-gptj",
        "builtin://tiny-bert",
        "builtin://tiny-llama",
    ],
)
def test_builtin_transformers_models_run_on_ascend_npu(source: str) -> None:
    environment = _environment(source)
    environment.runtime.device = "npu"
    runtime = load_model_runtime(environment)
    with torch.no_grad():
        output = runtime.forward(torch.tensor([[2, 3, 4]]))
    assert runtime.device.type == "npu"
    assert output.logits.device.type == "npu"


@pytest.mark.integration
@pytest.mark.skipif(
    not loading_module.is_torch_npu_available(), reason="Ascend torch_npu is unavailable"
)
def test_builtin_transformer_lens_model_runs_on_ascend_npu() -> None:
    environment = _environment("builtin://tiny-tlens-gpt2", backend="transformer_lens")
    environment.runtime.device = "npu"
    runtime = load_model_runtime(environment)
    with torch.no_grad():
        output = runtime.forward(torch.tensor([[2, 3, 4]]))
    assert runtime.device.type == "npu"
    assert output.logits.device.type == "npu"


@pytest.mark.integration
@pytest.mark.parametrize(
    "source",
    [
        "builtin://tiny-gpt2",
        "builtin://tiny-gptj",
        "builtin://tiny-llama",
        "builtin://tiny-mistral",
        "builtin://tiny-phi",
        "builtin://tiny-gemma",
        "builtin://tiny-qwen2",
    ],
)
def test_causal_runtime_supports_prefill_and_cached_decode(source: str) -> None:
    runtime = load_model_runtime(_environment(source))
    coordinate = ModelCoordinate(ModelComponent.LAYER_INPUT, 0)
    input_ids = torch.tensor([[2, 3, 4, 5]])
    with runtime.capture(coordinate) as captured:
        with torch.no_grad():
            prefill = runtime.forward(input_ids[:, :3], use_cache=True)
            decoded = runtime.forward(
                input_ids[:, 3:],
                past_key_values=prefill.past_key_values,
                use_cache=True,
            )
    assert len(captured) == 2
    assert captured[0].shape[1] == 3
    assert captured[1].shape[1] == 1
    assert decoded.logits.shape == (1, 1, 64)


@pytest.mark.integration
def test_intermediate_logits_are_available_for_causal_runtime() -> None:
    runtime = load_model_runtime(_environment("builtin://tiny-gpt2"))
    coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)
    with runtime.capture(coordinate) as captured:
        with torch.no_grad():
            runtime.forward(torch.tensor([[2, 3, 4]]))
    logits = runtime.intermediate_logits(captured[0])
    raw_logits = runtime.project_logits(captured[0])
    assert logits.shape == (1, 3, 64)
    assert raw_logits.shape == (1, 3, 64)
    expected_raw = runtime.model.lm_head(captured[0])
    assert torch.equal(raw_logits, expected_raw)


@pytest.mark.integration
def test_paired_dataset_materializes_each_member_independently(tmp_path: Path) -> None:
    data = tmp_path / "pair.jsonl"
    data.write_text(
        '{"id": "pair", "positive": "longer", "negative": "x"}\n',
        encoding="utf-8",
    )
    config_path = tmp_path / "config.yaml"
    value = {
        "schema_version": "mi.core/v1",
        "experiment": {"name": "paired-layout"},
        "environment": {
            "model": {"backend": "toy", "source": "toy", "revision": "builtin-v1"},
            "tokenizer": {"source": "inherit", "max_length": 8},
            "data": {
                "pairs": {
                    "source": "./pair.jsonl",
                    "loader": "jsonl",
                    "fields": {
                        "id": "id",
                        "positive": "positive",
                        "negative": "negative",
                    },
                    "pairing": {
                        "mode": "paired",
                        "fields": ["positive", "negative"],
                    },
                    "tokenization": {"padding": "max_length"},
                }
            },
            "runtime": {
                "device": "cpu",
                "dtype": "float32",
                "cache_dir": "./cache",
                "output_dir": "./output",
            },
        },
        "steps": [
            {
                "id": "direction",
                "operator": "build_direction",
                "inputs": {"data": "$env.data.pairs"},
                "params": {
                    "positive_member": "positive",
                    "negative_member": "negative",
                    "component": "layer.input",
                    "layer": 0,
                },
            }
        ],
        "outputs": ["$steps.direction.direction"],
    }
    config_path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    config = ExperimentConfig.model_validate(value, strict=True)
    context = build_context(config, config_path)
    layouts = context.datasets["pairs"].layouts["pair"]
    assert set(layouts) == {"positive", "negative"}
    assert layouts["positive"][0].member == "positive"
    assert layouts["negative"][0].member == "negative"
    assert layouts["positive"][0].input_ids != layouts["negative"][0].input_ids
