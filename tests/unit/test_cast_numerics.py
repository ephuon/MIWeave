"""Small independent rounding/RNG checks, not original-repository parity."""

import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA

from mi.operators.shared.cast import condition_score, pairwise_pca, prepare_steering


def test_cast_pca_preserves_half_precision_centers_and_local_rng() -> None:
    h = np.array([[2048, 1, 0], [2050, 0, 1], [2048, 3, 2], [2050, 1, -1]], dtype=np.float16)
    expected = np.array(
        [[0, 0.5, -0.5], [2, -0.5, 0.5], [0, 1, 1.5], [2, -1, -1.5]], dtype=np.float16
    )
    state = np.random.get_state(legacy=True)
    direction, fit = pairwise_pca(h, 0)
    after = np.random.get_state(legacy=True)
    assert isinstance(state, tuple) and isinstance(after, tuple)
    assert state[0] == after[0] and state[2:] == after[2:]
    np.testing.assert_array_equal(state[1], after[1])
    np.testing.assert_array_equal(fit["pair_centers"]["values"], [[2048, 0.5, 0.5], [2048, 2, 0.5]])
    np.testing.assert_array_equal(fit["pca_input"]["values"], expected)
    assert fit["pca_input"]["dtype"] == "float16"
    # A float64 half-difference rewrite loses the intended float16 asymmetry.
    assert expected[0, 0] != (h.astype(np.float64)[0, 0] - h[1, 0]) / 2
    oracle = PCA(n_components=1, whiten=False, random_state=0).fit(expected)
    np.testing.assert_array_equal(fit["components_before_polarity"]["values"], oracle.components_)
    assert direction.dtype == np.float32
    projected = (h @ direction) / np.linalg.norm(direction)
    assert np.mean(projected[0::2] > projected[1::2]) >= np.mean(projected[0::2] < projected[1::2])
    repeated, again = pairwise_pca(h, 0)
    np.testing.assert_array_equal(direction, repeated)
    assert fit == again


@pytest.mark.parametrize(
    "h",
    [
        np.zeros((4, 3), dtype=np.float16),
        np.ones((3, 3), dtype=np.float16),
        np.ones((0, 3), dtype=np.float16),
        np.ones((4, 0), dtype=np.float16),
        np.ones((4, 3), dtype=np.int64),
        np.full((4, 3), np.nan, dtype=np.float16),
        np.full((4, 3), np.inf, dtype=np.float16),
    ],
)
def test_cast_pca_rejects_invalid_matrices(h) -> None:
    with pytest.raises(ValueError):
        pairwise_pca(h, 0)


@pytest.mark.parametrize("seed", [-1, 2**32])
def test_cast_pca_rejects_out_of_range_seed(seed) -> None:
    with pytest.raises(ValueError, match="32-bit NumPy seed"):
        pairwise_pca(np.array([[1, 0], [0, 1]], dtype=np.float16), seed)


def test_cast_missing_sklearn_fails_without_fallback(monkeypatch) -> None:
    def unavailable(name):
        assert name == "sklearn.decomposition"
        raise ImportError("intentional missing optional dependency")

    monkeypatch.setattr("mi.operators.shared.cast.import_module", unavailable)
    with pytest.raises(RuntimeError, match="requires scikit-learn"):
        pairwise_pca(np.array([[1, 0], [0, 1]], dtype=np.float16), 0)


def test_cast_behavior_scales_before_half_rounding():
    condition = np.array([1, 0, 0], dtype=np.float32)
    behavior = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    direction, projector, control = prepare_steering(
        condition, behavior, 1.5, dtype=torch.float16, device=torch.device("cpu")
    )
    assert direction.dtype == projector.dtype == control.dtype == torch.float16
    assert torch.equal(control, torch.tensor(1.5 * behavior, dtype=torch.float16))
    cast_first = torch.tensor(behavior, dtype=torch.float16) * 1.5
    assert not torch.equal(control, cast_first)
    assert torch.equal(projector, torch.diag(torch.tensor([1, 0, 0], dtype=torch.float16)))


def test_cast_condition_keeps_model_dtype_and_dot_norm_order():
    hidden = torch.tensor([[1, 2, 3], [2, 0, -1]], dtype=torch.float16)
    projector = torch.tensor([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=torch.float16)
    reduced, projected, score = condition_score(hidden, projector)
    expected_mean = hidden.mean(dim=0)
    expected_projection = torch.tanh(torch.matmul(projector, expected_mean))
    expected_score = torch.dot(expected_mean.flatten(), expected_projection.flatten()) / (
        torch.norm(expected_mean) * torch.norm(expected_projection)
    )
    assert reduced.dtype == projected.dtype == score.dtype == torch.float16
    assert torch.equal(reduced, expected_mean)
    assert torch.equal(projected, expected_projection)
    assert torch.equal(score, expected_score)
    with pytest.raises(ValueError, match="non-finite"):
        condition_score(torch.zeros_like(hidden), projector)


def test_cast_rejects_direction_underflow_after_half_conversion():
    with pytest.raises(ValueError, match="finite after dtype conversion"):
        prepare_steering(
            np.array([1e-20, 0], dtype=np.float32),
            np.ones(2, dtype=np.float32),
            1.5,
            dtype=torch.float16,
            device=torch.device("cpu"),
        )
