import json
from pathlib import Path

import pytest
import torch

from mi.core.executor import execute
from mi.core.validation import load_config
from mi.operators.circuits.acdc.operator import (
    _ACDC_REFERENCE_COMMIT,
    _acdc_prepared_batches,
    _enable_acdc_graph_hooks,
    _recompose_acdc_receiver,
)

FIXTURE = Path(__file__).parent / "fixtures" / "acdc_receiver_patch.json"
GRAPH_FIXTURE = Path(__file__).parent / "fixtures" / "acdc_tiny_graph.json"


def test_acdc_enables_every_hook_required_by_repository_graph() -> None:
    enabled: dict[str, bool] = {}

    class Model:
        def set_use_attn_result(self, value: bool) -> None:
            enabled["attn_result"] = value

        def set_use_split_qkv_input(self, value: bool) -> None:
            enabled["split_qkv"] = value

        def set_use_hook_mlp_in(self, value: bool) -> None:
            enabled["mlp_in"] = value

    _enable_acdc_graph_hooks(Model())
    assert enabled == {"attn_result": True, "split_qkv": True, "mlp_in": True}


def _repository_params() -> dict[str, object]:
    return {
        "objective": "kl_divergence",
        "metric_tokens": "last",
        "graph": {
            "attention_inputs": "split_qkv",
            "position_embeddings": "omit",
            "features": "component",
            "positions": "shared",
        },
    }


def test_repository_acdc_batches_equal_length_kl_records() -> None:
    prepared = [
        ({"id": "a"}, [1, 2], [3, 4]),
        ({"id": "b"}, [5, 6], [7, 8]),
    ]
    assert _acdc_prepared_batches(prepared, _repository_params()) == [prepared]


@pytest.mark.parametrize(
    ("prepared", "override"),
    [
        (
            [({"id": "a"}, [1], [2]), ({"id": "b"}, [3, 4], [5, 6])],
            {},
        ),
        (
            [({"id": "a"}, [1], [2]), ({"id": "b"}, [3], [4])],
            {"objective": "scorer"},
        ),
        (
            [({"id": "a"}, [1], [2]), ({"id": "b"}, [3], [4])],
            {"metric_tokens": "all_valid"},
        ),
    ],
)
def test_repository_acdc_keeps_unsupported_batches_record_local(
    prepared: list[tuple[dict[str, object], list[int], list[int]]],
    override: dict[str, object],
) -> None:
    params = {**_repository_params(), **override}
    assert _acdc_prepared_batches(prepared, params) == [[item] for item in prepared]


def test_receiver_recomposition_matches_fixed_official_commit_fixture() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    corrupted = torch.tensor(fixture["corrupted_receiver"], dtype=torch.float64)
    pairs = [
        (
            torch.tensor(sender["online"], dtype=torch.float64),
            torch.tensor(sender["corrupted"], dtype=torch.float64),
        )
        for sender in fixture["senders"]
    ]
    assert fixture["commit"] == _ACDC_REFERENCE_COMMIT
    assert len(fixture["source_archive_sha256"]) == 64
    assert torch.equal(
        _recompose_acdc_receiver(corrupted, pairs),
        torch.tensor(fixture["all_present"], dtype=torch.float64),
    )
    assert torch.equal(
        _recompose_acdc_receiver(corrupted, pairs[:1]),
        torch.tensor(fixture["second_removed"], dtype=torch.float64),
    )


def test_tiny_graph_order_effects_and_final_circuit_match_pinned_fixture(
    tmp_path: Path,
) -> None:
    fixture = json.loads(GRAPH_FIXTURE.read_text(encoding="utf-8"))
    config_path = Path(__file__).parents[1] / "golden" / "acdc_transformer_lens.yaml"
    config, issues = load_config(config_path)
    assert not issues and config is not None
    config.environment.runtime.cache_dir = str(tmp_path / "cache")
    config.environment.runtime.output_dir = str(tmp_path / "runs")
    result = execute(config, config_path=config_path)
    decisions = result.outputs["$steps.discover.decisions"].payload
    circuit = result.outputs["$steps.discover.circuit"].payload
    assert fixture["semantics_reference_commit"] == _ACDC_REFERENCE_COMMIT
    assert fixture["fixture_kind"] == "official_acdc_runtime_oracle"
    assert fixture["official_runtime_generated"] is True
    assert all(len(digest) == 64 for digest in fixture["source_files"].values())
    assert fixture["automatic_edge_removals"]
    assert decisions["baseline_loss"] == pytest.approx(fixture["baseline_loss"], abs=1e-6)
    assert decisions["initial_edge_count"] == fixture["initial_edge_count"]
    observed = [
        [row["sender"], row["receiver"], row["effect"], row["decision"]]
        for row in decisions["rows"]
    ]
    assert len(observed) == len(fixture["rows"])
    for actual, expected in zip(observed, fixture["rows"], strict=True):
        assert actual[:2] == expected[:2]
        assert actual[2] == pytest.approx(expected[2], abs=2e-5)
        assert actual[3] == expected[3]
    assert decisions["search_final_edge_count"] == fixture["final_edge_count"]
    assert circuit["edges"] == fixture["final_edges"]
