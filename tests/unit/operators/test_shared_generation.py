import math

import torch

from mi.operators.shared.generation import _js_divergence


def test_standard_jsd_is_symmetric_finite_and_zero_on_identity() -> None:
    left = torch.log_softmax(torch.tensor([[1.0, -0.5, 0.25]], dtype=torch.float64), -1)
    right = torch.log_softmax(torch.tensor([[-0.2, 0.8, 0.1]], dtype=torch.float64), -1)
    forward = _js_divergence(left, right, reverse=False)
    swapped = _js_divergence(right, left, reverse=False)
    identity = _js_divergence(left, left, reverse=False)
    assert torch.allclose(forward, swapped, atol=1e-12, rtol=0)
    assert torch.allclose(identity, torch.zeros_like(identity), atol=1e-12, rtol=0)
    assert math.isfinite(float(forward))
    assert float(forward) > 0


def test_repository_reverse_jsd_is_finite_and_nonnegative() -> None:
    left = torch.log_softmax(torch.tensor([[3.0, -1.0]], dtype=torch.float64), -1)
    right = torch.log_softmax(torch.tensor([[-1.0, 3.0]], dtype=torch.float64), -1)
    value = _js_divergence(left, right, reverse=True)
    assert math.isfinite(float(value))
    assert float(value) >= 0
