import torch

from tests.fixtures.paper_formulas import _fixture


def test_fixture_pins_all_work_package_4_and_5_reference_commits() -> None:
    fixture = _fixture()
    assert fixture["fixture_kind"] == "formula_semantics_regression"
    assert fixture["official_runtime_generated"] is False
    provenance = fixture["provenance"]
    assert provenance["rome"]["commit"] == "0874014"
    assert provenance["memit"]["commit"] == "80426f"
    assert provenance["dola"]["commit"] == "805230"
    assert provenance["knowledge_neurons"]["commit"] == "922dfd"
    assert provenance["sneuron"]["commit"] == "91982e"


def test_knowledge_neurons_left_right_and_analytic_ig_reference() -> None:
    case = _fixture()["knowledge_neurons_ig"]
    activation = torch.tensor(case["activation"], dtype=torch.float64)
    steps = int(case["steps"])

    def integrate(offset: int) -> torch.Tensor:
        alphas = torch.arange(offset, steps + offset, dtype=torch.float64) / steps
        gradients = 2 * alphas[:, None] * activation
        return activation * gradients.mean(0)

    assert torch.allclose(
        integrate(1),
        torch.tensor(case["riemann_right"], dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert torch.allclose(
        integrate(0),
        torch.tensor(case["riemann_left"], dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert torch.equal(
        activation.square(),
        torch.tensor(case["analytic"], dtype=torch.float64),
    )


def test_sneuron_source_only_fixture_has_stable_difference() -> None:
    case = _fixture()["sneuron_source_only"]
    selected = [unit for unit in case["source"] if unit not in set(case["target"])]
    assert selected == case["expected"]
