from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.models.handle import state_dict_digest
from mi.operators.shared.capture import _capture_many, _layout_tensors
from mi.runtime.checksums import file_sha256
from mi.webui.inspection import COMPONENTS, Inspector


def make_run(
    root: Path, *, source: str = "builtin://tiny-llama", paired: bool = False,
    checksum: bool = True, chunk: bool = False, padding: bool = False,
) -> Path:
    records = (
        [{"id": "one", "left": "ab ab", "right": "cd"}]
        if paired else [{"id": "one", "input": "ab ab"}, {"id": 2, "input": "cd"}]
    )
    data_path = root / "data.json"
    data_path.write_text(json.dumps(records), encoding="utf-8")
    dataset: dict[str, Any] = {"source": "./data.json", "loader": "json"}
    if checksum:
        dataset["checksum"] = f"sha256:{file_sha256(data_path)}"
    if paired:
        dataset["pairing"] = {"mode": "paired", "fields": ["left", "right"]}
    if padding:
        dataset["tokenization"] = {"padding": "max_length"}
    value: dict[str, Any] = {
        "schema_version": "mi.core/v1", "experiment": {"name": "inspection-test"},
        "environment": {
            "model": {"backend": "transformers", "source": source, "revision": "builtin-v1"},
            "data": {"prompts": dataset},
            "tokenizer": {"max_length": 12 if padding else 64},
            "runtime": {
                "seed": 7, "device": "cpu", "dtype": "float32",
                "cache_dir": "./cache", "output_dir": "./runs",
            },
        },
        "steps": [{
            "id": "capture", "operator": "capture_activations",
            "inputs": {"data": "$env.data.prompts"},
            "params": {"components": ["layer.output"], "layers": [0], "tokens": {"mode": "last"}},
        }],
        "outputs": ["$steps.capture.activations"],
    }
    if paired:
        value["steps"][0]["params"]["input_member"] = "left"
    path = root / "experiment.yaml"
    path.write_text(yaml.safe_dump(value), encoding="utf-8")
    manifest = execute(ExperimentConfig.model_validate(value), config_path=path).manifest_path
    if chunk:
        # A historical run can contain chunked datasets used by other operators.
        snapshot = json.loads(manifest.read_text())
        env = snapshot["resolved_config"]["environment"]
        env["tokenizer"]["max_length"] = 2
        env["data"]["prompts"]["tokenization"]["overflow"] = {"mode": "chunk"}
        manifest.write_text(json.dumps(snapshot), encoding="utf-8")
    return manifest


def open_inspector(manifest: Path, *, device: str | None = None) -> Inspector:
    inspector = Inspector(device=device)
    inspector.open(manifest)
    inspector.select_dataset("prompts")
    return inspector


def test_recollects_exact_activations_and_individual_heads_without_writing(tmp_path: Path) -> None:
    manifest = make_run(tmp_path, padding=True)
    (tmp_path / "experiment.yaml").unlink()
    before = {str(path): file_sha256(path) for path in tmp_path.rglob("*") if path.is_file()}
    inspector = open_inspector(manifest)
    result = inspector.observe(0)
    runtime = inspector.runtime
    assert runtime is not None
    ids, mask = _layout_tensors(runtime, result.layout)
    coordinates = [ModelCoordinate(ModelComponent(name), layer) for name in COMPONENTS
                   for layer in range(runtime.num_layers)]
    with torch.inference_mode():
        captures = _capture_many(runtime, ids, mask, coordinates)
    for coordinate, tensor in captures.items():
        np.testing.assert_allclose(
            result.activations[coordinate.component.value][coordinate.layer],
            tensor[0, result.positions].float().cpu().numpy(),
        )
    values = result.activations["layer.output"].astype(np.float64)
    np.testing.assert_allclose(result.rms("layer.output"), np.sqrt((values ** 2).mean(-1)))
    assert result.attention is not None
    assert result.attention.shape == (2, 2, len(result.positions), len(result.positions))
    coordinate = ModelCoordinate(ModelComponent.ATTENTION_PROBABILITIES, 0)
    with runtime.adapter.attention_capture_mode(coordinate), torch.inference_mode():
        attention = runtime.forward(ids, attention_mask=mask, output_attentions=True).attentions
    for layer in range(2):
        for head in range(2):
            expected = attention[layer][0, head].float().cpu().numpy()
            expected = expected[np.ix_(result.positions, result.positions)]
            expected[np.triu_indices(len(result.positions), k=1)] = np.nan
            np.testing.assert_allclose(result.attention[layer, head], expected)
    assert len(result.positions) == 5 < len(result.layout.input_ids)
    assert result.metadata["dataset_version"] == "Declared checksum verified"
    assert {str(p): file_sha256(p) for p in tmp_path.rglob("*") if p.is_file()} == before
    inspector.close()
    assert inspector.result is None and inspector.runtime is None


def test_paired_member_is_explicit_and_preserves_layout(tmp_path: Path) -> None:
    inspector = open_inspector(make_run(tmp_path, paired=True))
    with pytest.raises(ValueError, match="Paired input"):
        inspector.observe(0)
    left = inspector.observe(0, "left")
    right = inspector.observe(0, "right")
    assert len(left.positions) == 5 and len(right.positions) == 2
    assert left.metadata["member"] == "left" and right.metadata["member"] == "right"
    assert left.layout.member == "left" and right.layout.member == "right"


@pytest.mark.parametrize("mixed", [False, True])
def test_paired_pretokenized_members_preserve_ids_masks_and_spans(tmp_path, mixed) -> None:
    manifest = make_run(tmp_path, paired=True, checksum=False)
    record = {
        "id": "one",
        "left": "ab" if mixed else [1, 4, 7],
        "right": {
            "input_ids": [0, 1, 5, 7], "attention_mask": [0, 1, 1, 1],
            "special_token_mask": [0, 1, 0, 0], "answer_span": [2, 4],
        },
    }
    (tmp_path / "data.json").write_text(json.dumps([record]), encoding="utf-8")
    inspector = open_inspector(manifest)
    left = inspector.observe(0, "left")
    assert left.layout.member == "left"
    if not mixed:
        assert left.layout.input_ids == (1, 4, 7)
    right = inspector.observe(0, "right")
    assert right.layout.input_ids == (0, 1, 5, 7)
    assert right.positions == [1, 2, 3]
    assert right.layout.special_token_mask == (0, 1, 0, 0)
    assert right.layout.spans["answer_span"][0].start == 2
    assert right.layout.spans["answer_span"][0].end == 4
    assert right.display.pieces == tuple(right.layout.tokens[p] for p in right.positions)
    runtime = inspector.runtime
    ids, mask = _layout_tensors(runtime, right.layout)
    coordinate = ModelCoordinate(ModelComponent("layer.output"), 0)
    with torch.inference_mode():
        expected = _capture_many(runtime, ids, mask, [coordinate])[coordinate]
    np.testing.assert_allclose(
        right.activations["layer.output"][0],
        expected[0, right.positions].float().cpu().numpy(),
    )
    inspector.close()


@pytest.mark.parametrize("field", ["model_fingerprint", "tokenizer_fingerprint"])
def test_rejects_changed_model_identity(tmp_path: Path, field: str) -> None:
    manifest = make_run(tmp_path)
    value = json.loads(manifest.read_text())
    value[field] = "wrong"
    manifest.write_text(json.dumps(value))
    inspector = open_inspector(manifest)
    with pytest.raises(ValueError, match="identity"):
        inspector.observe(0)
    assert inspector.result is None and inspector.runtime is None


def test_rejects_changed_checksum(tmp_path: Path) -> None:
    manifest = make_run(tmp_path)
    (tmp_path / "data.json").write_text('[{"id": "one", "input": "changed"}]')
    inspector = Inspector()
    inspector.open(manifest)
    with pytest.raises(ValueError, match="checksum mismatch"):
        inspector.select_dataset("prompts")


def test_unversioned_data_warns_and_detects_change_after_selection(tmp_path: Path) -> None:
    inspector = open_inspector(make_run(tmp_path, checksum=False))
    result = inspector.observe(0)
    assert "cannot be verified" in result.metadata["dataset_version"]
    (tmp_path / "data.json").write_text('[{"id": "one", "input": "different"}]')
    with pytest.raises(ValueError, match="changed after selection"):
        inspector.observe(0)
    assert inspector.result is None


def test_unsupported_attention_does_not_block_activations(tmp_path: Path) -> None:
    inspector = open_inspector(make_run(tmp_path, source="builtin://tiny-gpt2"))
    result = inspector.observe(0)
    assert set(result.activations) == set(COMPONENTS)
    assert result.attention is None and "does not support" in result.attention_note


def test_chunked_input_is_not_silently_shortened(tmp_path: Path) -> None:
    inspector = open_inspector(make_run(tmp_path, chunk=True))
    with pytest.raises(ValueError, match="Multi-chunk"):
        inspector.observe(0)
    assert inspector.result is None


def test_failure_restores_model_mode_attention_and_hooks(tmp_path: Path, monkeypatch) -> None:
    inspector = open_inspector(make_run(tmp_path))
    inspector.observe(0)
    runtime = inspector.runtime
    assert runtime is not None
    runtime.model.train()
    before = state_dict_digest(runtime.model)
    original_attention = runtime.model.config._attn_implementation
    original_forward = runtime.forward

    def fail_attention(*args, **kwargs):
        if kwargs.get("output_attentions"):
            raise RuntimeError("injected attention failure")
        return original_forward(*args, **kwargs)

    monkeypatch.setattr(runtime, "forward", fail_attention)
    with pytest.raises(RuntimeError, match="injected"):
        inspector.observe(0)
    assert inspector.result is None
    assert runtime.model.training
    assert runtime.model.config._attn_implementation == original_attention
    assert state_dict_digest(runtime.model) == before
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for module in runtime.model.modules())


def test_unrelated_missing_assets_and_models_are_not_loaded(tmp_path: Path) -> None:
    manifest = make_run(tmp_path)
    value = json.loads(manifest.read_text())
    environment = value["resolved_config"]["environment"]
    environment["assets"] = {"unused": {"kind": "direction", "source": "/missing/asset"}}
    environment["models"] = {
        "unused": {"backend": "transformers", "source": "/missing/model"},
    }
    manifest.write_text(json.dumps(value))
    inspector = open_inspector(manifest, device="cpu")
    assert inspector.observe(0).metadata["device_override"] == "cpu"


def test_missing_dataset_and_invalid_manifest_report_errors(tmp_path: Path) -> None:
    manifest = make_run(tmp_path)
    inspector = open_inspector(manifest)
    (tmp_path / "data.json").unlink()
    with pytest.raises(FileNotFoundError):
        inspector.observe(0)
    assert inspector.result is None
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"schema_version": "other"}')
    with pytest.raises(ValueError, match="manifest"):
        inspector.open(invalid)
    assert inspector.experiment is None and inspector.runtime is None
