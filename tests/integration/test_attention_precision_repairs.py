from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from mi.core.artifacts import Artifact, LocalArtifactStore
from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.operators.builtin import install_builtin_implementations
from mi.operators.evaluation.score_attention_outliers.operator import score_attention_outliers
from mi.operators.observation.capture_attention_maps.operator import capture_attention_maps
from mi.operators.registry import build_default_registry
from tests.expansion_helpers import assert_model_unchanged, snapshot_model, toy_config, toy_context
from tests.fixtures.attention_precision import attention_score_params, failed_fp16_attention_values
from tests.fixtures.transformers_context import _tiny_llama_context


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_real_attention_capture_score_persistence_and_cache(tmp_path: Path, dtype: str) -> None:
    raw = toy_config(tmp_path).model_dump(mode="json")
    raw["environment"]["model"] = {
        "backend": "transformers",
        "source": "builtin://tiny-llama",
        "revision": "builtin-v1",
    }
    raw["environment"]["runtime"]["dtype"] = dtype
    raw["steps"] = [
        {
            "id": "maps",
            "operator": "capture_attention_maps",
            "inputs": {"data": "$env.data.records"},
            "params": {"layers": [0], "quantity": "probabilities", "head_reduction": "none"},
        },
        {
            "id": "score",
            "operator": "score_attention_outliers",
            "inputs": {"maps": "$steps.maps.maps"},
            "params": attention_score_params(),
        },
    ]
    raw["outputs"] = ["$steps.maps.maps", "$steps.score.outliers"]
    config = ExperimentConfig.model_validate(raw)
    path = tmp_path / "run.yaml"
    result = execute(config, config_path=path)
    maps = result.outputs["$steps.maps.maps"]
    assert {row["source_dtype"] for row in maps.payload["rows"]} == {dtype}
    for row in maps.payload["rows"]:
        values = torch.tensor(row["values"], dtype=torch.float64)
        assert torch.equal(values, values.to(getattr(torch, dtype)).double())
    assert result.outputs["$steps.score.outliers"].payload["rows"]
    maps.verify_integrity()
    restored = Artifact.from_dict(json.loads(Path(maps.storage_location).read_text()))
    assert restored.fingerprint == maps.fingerprint
    assert restored.payload == maps.payload
    cached = execute(config, config_path=path)
    assert cached.cache_hits == 2
    assert {key: value.fingerprint for key, value in result.outputs.items()} == {
        key: value.fingerprint for key, value in cached.outputs.items()
    }


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_capture_uses_actual_tensor_precision_and_restores_state(tmp_path: Path, dtype) -> None:
    ctx = _tiny_llama_context(toy_context(tmp_path))
    runtime = ctx.model_runtime
    runtime.model.to(dtype=dtype).train()
    # Deliberately disagree: capture must inspect the actual returned tensor.
    runtime.dtype = torch.float32 if dtype != torch.float32 else torch.float16
    before = snapshot_model(runtime.model)
    attention_implementation = runtime.model.config._attn_implementation
    maps = capture_attention_maps(
        ctx,
        {"data": ctx.datasets["records"]},
        {"layers": [0], "quantity": "probabilities", "head_reduction": "none"},
        "maps",
    )["maps"]
    assert {row["source_dtype"] for row in maps.payload["rows"]} == {
        str(dtype).removeprefix("torch.")
    }
    assert_model_unchanged(runtime.model, before)
    assert runtime.model.config._attn_implementation == attention_implementation
    score_attention_outliers(ctx, {"maps": maps}, attention_score_params(), "score")
    assert_model_unchanged(runtime.model, before)


def test_mixed_precision_rows_validate_independently(tmp_path: Path) -> None:
    values = failed_fp16_attention_values().tolist()
    low_precision = {"record_id": "low", "layer": 0, "values": values, "source_dtype": "float16"}
    full_precision = {
        "record_id": "full",
        "layer": 0,
        "values": [[[1.0]]],
        "source_dtype": "float32",
    }
    payload = {
        "quantity": "probabilities",
        "head_reduction": "none",
        "rows": [low_precision, full_precision],
    }
    ctx = toy_context(tmp_path)
    before = snapshot_model(ctx.model_runtime.model)
    output = score_attention_outliers(
        ctx, {"maps": Artifact("AttentionMapSet", payload)}, attention_score_params(), "score"
    )["outliers"]
    assert {row["record_id"] for row in output.payload["rows"]} == {"low", "full"}
    full_precision["values"] = values
    with pytest.raises(ValueError, match="sum to one.*full"):
        score_attention_outliers(
            ctx, {"maps": Artifact("AttentionMapSet", payload)}, attention_score_params(), "score"
        )
    assert_model_unchanged(ctx.model_runtime.model, before)


def test_precision_metadata_is_integrity_protected_and_old_cache_is_rejected(
    tmp_path: Path,
) -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    expected = {
        "capture_attention_maps": "attention-capture-source-precision-v3",
        "score_attention_outliers": "attention-outliers-source-precision-v2",
    }
    for operator, version in expected.items():
        assert registry.get(operator).implementation_version == version
    maps = Artifact(
        "AttentionMapSet",
        {
            "quantity": "probabilities",
            "head_reduction": "none",
            "rows": [
                {
                    "record_id": "observed",
                    "layer": 31,
                    "values": failed_fp16_attention_values().tolist(),
                    "source_dtype": "float16",
                }
            ],
        },
    )
    store = LocalArtifactStore(tmp_path / "cache")
    version = expected["capture_attention_maps"]
    store.save_step("maps", {"maps": maps}, implementation_version=version)
    assert store.load_step("maps", implementation_version=version)["maps"].payload == maps.payload
    assert (
        store.load_step("maps", implementation_version="toy-paper-golden-v1-selectors-v2") is None
    )
    old_store = LocalArtifactStore(tmp_path / "old-cache")
    old_store.save_step(
        "maps", {"maps": maps}, implementation_version="toy-paper-golden-v1-selectors-v2"
    )
    assert old_store.load_step("maps", implementation_version=version) is None
    path = tmp_path / "cache/maps/maps.json"
    serialized = json.loads(path.read_text())
    serialized["payload"]["rows"][0]["source_dtype"] = "bfloat16"
    path.write_text(json.dumps(serialized))
    assert store.load_step("maps", implementation_version=version) is None
