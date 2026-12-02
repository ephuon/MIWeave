import torch

from tests.fixtures.paper_formulas import _fixture


def test_memit_reference_batched_linear_solve() -> None:
    case = _fixture()["memit_linear_solve"]
    moment = torch.tensor(case["moment"], dtype=torch.float64)
    keys = torch.tensor(case["keys"], dtype=torch.float64)
    residuals = torch.tensor(case["residuals"], dtype=torch.float64)
    system = float(case["moment_weight"]) * moment + keys @ keys.T
    update = residuals @ torch.linalg.solve(system, keys).T
    assert torch.allclose(
        update,
        torch.tensor(case["update"], dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
