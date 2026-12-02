import pytest
import torch

from mi.core.tensor_sidecars import load_tensor_sidecar
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from tests.fixtures.masked_layout import _context, _dataset, _runtime


@pytest.mark.parametrize("method", ["activation", "riemann_left", "riemann_right"])
def test_fused_diagnostics_match_dense_scores_and_signed_threshold(tmp_path, method):
    runtime = _runtime()
    data, _, _ = _dataset(runtime)
    context = _context(tmp_path, runtime, data)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    dense = registry.get("attribute_units")
    fused = registry.get("attribute_select_units")
    raw = {"layers": [0]}
    if method == "activation":
        raw["method"] = "activation"
    else:
        raw.update(steps=3, integration_batch_size=2, integration_rule=method)
    dense_params = dense.params_model.model_validate(raw).model_dump(exclude_none=True)
    fused_params = fused.params_model.model_validate(
        {
            **raw,
            "threshold_ratio": 0.5,
            "emit_diagnostics": True,
        }
    ).model_dump(exclude_none=True)
    dense_output = dense.implementation(context, {"data": data}, dense_params, "dense")["scores"]
    outputs = fused.implementation(context, {"data": data}, fused_params, "fused")
    diagnostic = outputs["diagnostics"].payload
    scores = torch.from_numpy(load_tensor_sidecar(diagnostic["scores"]))
    expected = torch.tensor(dense_output.payload["records"][0]["layers"]["0"])
    assert scores.shape == (1, 1, expected.numel())
    assert torch.equal(scores[0, 0], expected)
    indices = torch.nonzero(expected >= expected.max() * 0.5).flatten().tolist()
    assert outputs["selection"].payload["records"][0]["layers"] == (
        {"0": indices} if indices else {}
    )
    assert diagnostic["row_index"] == [
        {
            "record_id": "fact-1",
            "group_values": {},
            "target_token_id": 7,
            "target_token_index": 2,
            "layers": [0],
        }
    ]
    activations = torch.from_numpy(load_tensor_sidecar(diagnostic["base_activations"]))
    logits = load_tensor_sidecar(diagnostic["target_logits"])
    assert activations.shape == scores.shape
    assert logits.shape == (1, 64)
    if method == "activation":
        assert torch.equal(activations, scores)
    assert not list(context.cache_dir.rglob("*.incomplete"))
