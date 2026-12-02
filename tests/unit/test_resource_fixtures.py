import numpy as np

from tests.fixtures.resources import _real_fourier_basis, context_probe_records


def test_generated_grokking_basis_uses_real_fourier_column_order() -> None:
    basis = _real_fourier_basis(113)

    assert basis.shape == (113, 113)
    assert np.allclose(basis.T @ basis, np.eye(113), atol=1e-12, rtol=1e-12)
    x = np.arange(113)
    assert np.allclose(basis[:, 1], np.sqrt(2 / 113) * np.cos(2 * np.pi * x / 113))
    assert np.allclose(basis[:, 2], np.sqrt(2 / 113) * np.sin(2 * np.pi * x / 113))


def test_context_probe_fixture_does_not_encode_labels_in_the_probe_token() -> None:
    records = context_probe_records()

    assert {record["knowledge_label"] for record in records} == {0, 1}
    assert len(records) == 40
    assert {
        label: sum(record["knowledge_label"] == label for record in records) for label in (0, 1)
    } == {0: 20, 1: 20}
    assert {
        label: {
            split: sum(
                record["knowledge_label"] == label and record["split"] == split
                for record in records
            )
            for split in ("train", "test")
        }
        for label in (0, 1)
    } == {
        0: {"train": 16, "test": 4},
        1: {"train": 16, "test": 4},
    }
    assert {record["prompt"].split("Question:", maxsplit=1)[1] for record in records} == {
        " Is Paris in France?"
    }
    assert len({record["prompt"].split("Question:", maxsplit=1)[0] for record in records}) == 2
