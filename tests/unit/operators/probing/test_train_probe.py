from pathlib import Path

import pytest
import torch

from mi.core.artifacts import LocalArtifactStore
from mi.operators.probing.train_probe import operator as common_operators
from mi.runtime.context import ExecutionContext
from tests.fixtures.probe import _activations


def _context(tmp_path: Path, *, default_batch_size: int) -> ExecutionContext:
    return ExecutionContext(
        Path("probe.yaml"),
        model=None,  # type: ignore[arg-type]
        tokenizer=None,  # type: ignore[arg-type]
        datasets={},
        assets={},
        seed=7,
        cache_dir=tmp_path,
        output_dir=tmp_path,
        artifact_store=LocalArtifactStore(tmp_path),
        default_batch_size=default_batch_size,
    )


def test_train_probe_uses_runtime_batch_size_unless_step_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed: list[int] = []

    def fake_fit(
        features: torch.Tensor,
        targets: torch.Tensor,
        *,
        classes: int,
        params: dict[str, object],
        seed: int,
        zero_input: bool,
        device: torch.device,
    ) -> torch.nn.Linear:
        del targets, seed, zero_input, device
        observed.append(int(params["batch_size"]))
        return torch.nn.Linear(features.shape[1], classes, dtype=torch.float32)

    monkeypatch.setattr(common_operators, "_fit_linear_probe", fake_fit)
    base_params = {
        "group_by": "task",
        "train_fraction": 0.5,
        "controls": ["zero_input"],
        "epochs": 1,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
    }
    context = _context(tmp_path, default_batch_size=3)

    common_operators.train_probe(
        context,
        {"activations": _activations()},
        base_params,
        "probe",
    )
    assert observed == [3, 3]
    assert "batch_size" not in base_params

    observed.clear()
    common_operators.train_probe(
        context,
        {"activations": _activations()},
        {**base_params, "batch_size": 2},
        "probe",
    )
    assert observed == [2, 2]


@pytest.mark.parametrize("solver", ["liblinear", "lbfgs"])
def test_train_probe_routes_sklearn_without_a_device_argument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, solver: str
) -> None:
    observed = []

    def fake_fit(features, targets, *, classes, params, seed, zero_input):
        observed.append((params["solver"], zero_input))
        return torch.nn.Linear(features.shape[1], classes)

    def unexpected_linear(*args, **kwargs):
        pytest.fail("sklearn solver was routed to the torch fitter")

    monkeypatch.setattr(common_operators, "_fit_sklearn_probe", fake_fit)
    monkeypatch.setattr(common_operators, "_fit_linear_probe", unexpected_linear)
    common_operators.train_probe(
        _context(tmp_path, default_batch_size=3),
        {"activations": _activations()},
        {
            "solver": solver,
            "group_by": "task",
            "train_fraction": 0.5,
            "controls": ["zero_input"],
        },
        "probe",
    )
    assert observed == [(solver, False), (solver, True)]


def test_probability_loss_matches_repository_probe_training() -> None:
    features = torch.tensor(
        [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    params = {
        "loss_input": "probabilities",
        "batch_size": 4,
        "epochs": 3,
        "learning_rate": 0.0001,
        "weight_decay": 0.0,
    }
    seed = 19

    actual = common_operators._fit_linear_probe(
        features,
        targets,
        classes=2,
        params=params,
        seed=seed,
        zero_input=False,
        device=torch.device("cpu"),
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        expected = torch.nn.Linear(2, 2)
        optimizer = torch.optim.Adam(expected.parameters(), lr=0.0001)
        loss_function = torch.nn.CrossEntropyLoss()
        dataset = torch.utils.data.TensorDataset(
            features, torch.nn.functional.one_hot(targets, num_classes=2).float()
        )
        loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True)
        for _ in range(3):
            for batch_features, batch_targets in loader:
                optimizer.zero_grad()
                probabilities = torch.nn.functional.softmax(
                    expected(batch_features), dim=-1
                )
                loss = loss_function(probabilities, batch_targets)
                loss.backward()
                optimizer.step()

    torch.testing.assert_close(actual.weight, expected.weight, rtol=0, atol=0)
    torch.testing.assert_close(actual.bias, expected.bias, rtol=0, atol=0)


def test_fixed_probe_split_is_explicit_balanced_and_seed_independent() -> None:
    labels = {"a-train": "A", "a-test": "A", "b-train": "B", "b-test": "B"}
    splits = {
        "a-train": "train",
        "a-test": "test",
        "b-train": "train",
        "b-test": "test",
    }

    train, test = common_operators._fixed_split_records(labels, splits)

    assert train == {"a-train", "b-train"}
    assert test == {"a-test", "b-test"}


def test_fixed_probe_split_rejects_a_class_missing_from_test() -> None:
    with pytest.raises(ValueError, match="test split has no records"):
        common_operators._fixed_split_records(
            {"a": "A", "b": "B", "c": "B"},
            {"a": "train", "b": "train", "c": "test"},
        )
