import torch

from mi.operators.generation.dola.operator import _dola_scores
from mi.operators.shared.generation import _dola_score_details
from tests.fixtures.paper_formulas import _fixture


class _IdentityLogitRuntime:
    @staticmethod
    def intermediate_logits(hidden: torch.Tensor) -> torch.Tensor:
        return hidden

    @staticmethod
    def project_logits(hidden: torch.Tensor) -> torch.Tensor:
        return hidden


def test_dola_log_ratio_and_apc_match_reference_case() -> None:
    case = _fixture()["dola"]
    mature = torch.tensor(case["mature_logits"], dtype=torch.float64)[None, None]
    premature = torch.tensor(case["premature_logits"], dtype=torch.float64)[None, None]
    scores, chosen = _dola_scores(
        _IdentityLogitRuntime(),
        {0: premature, 1: mature},
        mature_depth=1,
        premature_depths=[0],
        selection="fixed",
        divergence="jsd",
        relative_top=float(case["relative_top"]),
        implausible_score=-torch.inf,
    )
    mature_log = mature.float().log_softmax(-1)
    premature_log = premature.float().log_softmax(-1)
    expected = mature_log - premature_log
    expected[..., int(case["implausible_index"])] = -torch.inf
    assert torch.equal(chosen, torch.zeros_like(chosen))
    assert torch.allclose(scores[..., :2], expected[..., :2], atol=1e-6, rtol=0)
    assert torch.isneginf(scores[..., int(case["implausible_index"])]).all()


def test_dola_only_normalizes_the_mature_projection() -> None:
    class ProjectionRuntime:
        @staticmethod
        def intermediate_logits(hidden: torch.Tensor) -> torch.Tensor:
            return hidden * 10

        @staticmethod
        def project_logits(hidden: torch.Tensor) -> torch.Tensor:
            return hidden

    premature = torch.tensor([[[1.0, 2.0, 3.0]]])
    mature = torch.tensor([[[0.1, 0.2, 0.3]]])

    _, _, details = _dola_score_details(
        ProjectionRuntime(),
        {16: premature, 32: mature},
        mature_depth=32,
        premature_depths=[16],
        selection="fixed",
        divergence="jsd",
        relative_top=0.0,
        implausible_score=-torch.inf,
    )

    assert torch.equal(details["mature_logits"], mature * 10)
    assert torch.equal(details["premature_logits"], premature.unsqueeze(-2))


def test_dola_baseline_preserves_the_paper_runtime_dtype() -> None:
    mature = torch.tensor([[[0.1, 0.2, 0.3]]], dtype=torch.float16)

    scores, chosen, _ = _dola_score_details(
        _IdentityLogitRuntime(),
        {32: mature},
        mature_depth=32,
        premature_depths=[],
        selection="none",
        divergence="jsd",
        relative_top=0.0,
        implausible_score=-torch.inf,
    )

    assert scores.dtype == torch.float16
    assert torch.equal(scores, mature.log_softmax(-1))
    assert torch.equal(chosen, torch.full((1, 1), -1, dtype=torch.long))
