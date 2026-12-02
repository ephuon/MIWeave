import torch

from tests.fixtures.paper_formulas import _fixture


def test_rome_rank_one_reference_linear_algebra() -> None:
    case = _fixture()["rome_rank_one"]
    moment = torch.tensor(case["moment"], dtype=torch.float64)
    key = torch.tensor(case["key"], dtype=torch.float64)
    residual = torch.tensor(case["residual"], dtype=torch.float64)
    direction = torch.linalg.solve(moment, key)
    update = torch.outer(residual, direction) / torch.dot(key, direction)
    assert torch.allclose(
        direction,
        torch.tensor(case["preconditioned_key"], dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert torch.allclose(
        update,
        torch.tensor(case["update"], dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert torch.linalg.matrix_rank(update) == 1
