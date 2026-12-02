from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.handle import ModelHandle
from mi.operators.expansion import (
    measure_checkpoint_series,
)
from mi.runtime.model_runtime import ModelRuntime
from tests.expansion_helpers import (
    artifact,
    assert_model_unchanged,
    dataset,
    snapshot_model,
)


def _checkpoint_inputs(context, tmp_path: Path, *, corrupt_checksum=False, bad_shape=False):
    paths = []
    for step, delta in ((0, 0.0), (1, 0.05)):
        state = {
            name: value.detach().clone() + delta
            for name, value in context.model.model.state_dict().items()
        }
        if bad_shape and step == 1:
            state["embedding.weight"] = state["embedding.weight"][:-1]
        path = tmp_path / f"checkpoint-{step}.pt"
        torch.save(state, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        paths.append(
            {
                "step": step,
                "path": str(path),
                "checksum": f"sha256:{'0' * 64 if corrupt_checksum else digest}",
            }
        )
    manifest = artifact("CheckpointSeriesManifest", {"checkpoints": paths})
    basis = artifact("tensor", {"matrix": torch.eye(5, dtype=torch.float64).tolist()})
    records = []
    for split, values in (("train", [(0, 1), (1, 2)]), ("test", [(2, 3), (3, 4)])):
        for index, (a, b) in enumerate(values):
            records.append(
                {
                    "id": f"{split}-{index}",
                    "input": "x",
                    "a": a,
                    "b": b,
                    "c": (a + b) % 5,
                    "split": split,
                    "_groups": {"split": split},
                }
            )
    return dataset(context, records), manifest, basis


def _checkpoint_params(measures=None):
    return {
        "operation": "modular_addition",
        "modulus": 5,
        "input_fields": ["a", "b"],
        "target_field": "c",
        "split_group": "split",
        "train_value": "train",
        "test_value": "test",
        "key_frequencies": [1],
        "measures": measures
        or [
            "loss",
            "accuracy",
            "restricted_loss",
            "excluded_loss",
            "weight_l2",
            "logit_frequency_coefficient",
        ],
        "embedding_component": {"component": "token_embedding.weight"},
        "mlp_component": {"component": "mlp.post_activation", "layer": 0},
        "unembedding_component": {"component": "unembedding.weight"},
        "compute_dtype": "float64",
    }


def _run_checkpoint_series_on_tiny_transformer_lens(
    context, tmp_path: Path, *, device="cpu"
) -> None:
    transformer_lens = pytest.importorskip("transformer_lens")
    config = transformer_lens.HookedTransformerConfig(
        n_layers=1,
        d_model=16,
        n_ctx=8,
        d_head=8,
        n_heads=2,
        d_mlp=32,
        d_vocab=16,
        act_fn="relu",
        normalization_type=None,
        device=device,
    )
    model = transformer_lens.HookedTransformer(config).eval()
    handle = ModelHandle.from_model(
        model, source="tiny-tl-checkpoint", revision="fixture", backend="transformer_lens"
    )
    context.model = handle
    context.model_runtime = ModelRuntime(
        handle,
        context.tokenizer,
        TransformerLensAdapter(model),
        torch.device(device),
        torch.float32,
    )
    data, manifest, basis = _checkpoint_inputs(context, tmp_path)
    before = snapshot_model(model)
    rows = measure_checkpoint_series(
        context,
        {"data": data, "checkpoints": manifest, "fourier_basis": basis},
        _checkpoint_params(["loss", "fourier_embedding_norm"]),
        "tl-checkpoints",
    )["measures"].payload["rows"]
    assert {row["measure"] for row in rows} == {"loss", "fourier_embedding_norm"}
    expected_norms = {}
    for checkpoint in manifest.payload["checkpoints"]:
        state = torch.load(checkpoint["path"], map_location="cpu", weights_only=True)
        # The fixture basis is identity; frequency 1 selects columns 0, 1, 2.
        embedding = state["embed.W_E"][:3].to(torch.float64)
        expected_norms[checkpoint["step"]] = float(embedding.square().sum().sqrt())
    for row in rows:
        if row["measure"] == "fourier_embedding_norm":
            assert row["value"] == expected_norms[row["checkpoint_step"]]
    assert_model_unchanged(model, before)
