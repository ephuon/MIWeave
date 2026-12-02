from pathlib import Path

import pytest
import torch

from mi.core.executor import execute
from mi.core.tensor_sidecars import load_tensor_sidecar
from mi.core.validation import load_config

ROOT = Path(__file__).parent
PAPER_SMOKES = [
    "context_transformers",
    "actadd_transformers",
    "rome_transformers",
    "memit",
    "dola",
    "knowledge_neurons",
    "sneuron",
    "acdc_transformer_lens",
]


def run(name: str, tmp_path: Path):
    path = ROOT / f"{name}.yaml"
    config, issues = load_config(path)
    assert not issues
    assert config is not None
    config.environment.runtime.cache_dir = str(tmp_path / "cache")
    config.environment.runtime.output_dir = str(tmp_path / "runs")
    return execute(config, config_path=path)


@pytest.mark.golden
@pytest.mark.parametrize("name", PAPER_SMOKES)
def test_paper_smoke_second_run_uses_validated_cache(name: str, tmp_path: Path) -> None:
    first = run(name, tmp_path)
    second = run(name, tmp_path)
    assert first.run_id != second.run_id
    assert second.cache_hits > 0
    assert all(
        artifact.storage_location and Path(artifact.storage_location).is_file()
        for artifact in second.outputs.values()
    )


@pytest.mark.golden
def test_context_probe_slice(tmp_path: Path) -> None:
    result = run("context", tmp_path)
    metrics = result.outputs["$steps.information.metrics"].payload
    assert metrics["count"] == 2
    assert metrics["v_information"] > 0


@pytest.mark.golden
def test_activation_addition_slice(tmp_path: Path) -> None:
    result = run("actadd", tmp_path)
    baseline = result.outputs["$steps.baseline.generations"].payload
    changed = result.outputs["$steps.changed.generations"].payload
    no_plan = result.outputs["$steps.no_plan.generations"].payload
    assert baseline["rows"] == no_plan["rows"]
    assert baseline != changed


@pytest.mark.golden
def test_context_probe_transformers_slice(tmp_path: Path) -> None:
    result = run("context_transformers", tmp_path)
    metrics = result.outputs["$steps.information.metrics"].payload
    probes = result.outputs["$steps.probe.probes"].payload
    assert metrics["count"] == 2
    assert metrics["v_information"] > 0
    assert {item["variant"] for item in probes["items"]} == {
        "conditional",
        "zero_input",
    }


@pytest.mark.golden
def test_activation_addition_transformers_slice(tmp_path: Path) -> None:
    result = run("actadd_transformers", tmp_path)
    baseline = result.outputs["$steps.baseline.generations"].payload["rows"]
    no_plan = result.outputs["$steps.no_plan.generations"].payload["rows"]
    changed = result.outputs["$steps.changed.generations"].payload["rows"]
    baseline_score = result.outputs["$steps.baseline_score.scores"].payload["rows"][0]
    changed_score = result.outputs["$steps.changed_score.scores"].payload["rows"][0]
    direction = result.outputs["$steps.direction.direction"].payload
    assert baseline == no_plan
    assert changed
    assert baseline_score["mean_nll"] != changed_score["mean_nll"]
    assert direction["model_fingerprint"]
    assert direction["tokenizer_fingerprint"]


@pytest.mark.golden
def test_rome_toy_slice_preserves_base_and_produces_rank_one_update(
    tmp_path: Path,
) -> None:
    result = run("rome", tmp_path)
    before = result.outputs["$steps.before.evaluation"].payload["rows"][0]["scores"][0]
    after = result.outputs["$steps.after.evaluation"].payload["rows"][0]["scores"][0]
    base_after = result.outputs["$steps.base_after.evaluation"].payload["rows"][0]["scores"][0]
    update = result.outputs["$steps.update.updates"].payload["updates"][0]
    assert update["rank"] == 1
    assert torch.isfinite(torch.tensor(after["mean_nll"]))
    assert after["mean_nll"] != before["mean_nll"]
    assert base_after == before


@pytest.mark.golden
def test_acdc_slice_is_deterministic(tmp_path: Path) -> None:
    first = run("acdc", tmp_path / "first")
    second = run("acdc", tmp_path / "second")
    first_circuit = first.outputs["$steps.discover.circuit"].payload
    second_circuit = second.outputs["$steps.discover.circuit"].payload
    assert first_circuit["fingerprint"] == second_circuit["fingerprint"]
    assert first_circuit["candidate_edges"]


@pytest.mark.golden
def test_acdc_kept_edges_are_threshold_monotone(tmp_path: Path) -> None:
    path = ROOT / "acdc.yaml"
    low, issues = load_config(path)
    assert not issues and low is not None
    high = low.model_copy(deep=True)
    low.environment.runtime.cache_dir = str(tmp_path / "low-cache")
    low.environment.runtime.output_dir = str(tmp_path / "low-runs")
    high.environment.runtime.cache_dir = str(tmp_path / "high-cache")
    high.environment.runtime.output_dir = str(tmp_path / "high-runs")
    high.steps[0].params["threshold"] = 1_000.0
    low_result = execute(low, config_path=path)
    high_result = execute(high, config_path=path)
    low_kept = low_result.outputs["$steps.discover.circuit"].payload["kept_edges"]
    high_kept = high_result.outputs["$steps.discover.circuit"].payload["kept_edges"]
    assert len(high_kept) <= len(low_kept)


@pytest.mark.golden
def test_acdc_transformer_lens_slice_runs_real_backend(tmp_path: Path) -> None:
    result = run("acdc_transformer_lens", tmp_path)
    circuit = result.outputs["$steps.discover.circuit"].payload
    decisions = result.outputs["$steps.discover.decisions"].payload
    candidates = {(item["sender"], item["receiver"]) for item in circuit["candidate_edges"]}
    assert candidates
    assert {(item["sender"], item["receiver"]) for item in circuit["edges"]}.issubset(candidates)
    assert decisions["initial_edge_count"] >= len(decisions["rows"])
    assert decisions["search_final_edge_count"] == sum(
        row["decision"] == "keep" for row in decisions["rows"]
    )
    assert decisions["baseline_loss"] == pytest.approx(0.0, abs=1e-6)
    assert all(
        row["effect"] == pytest.approx(row["candidate_loss"] - row["current_loss"])
        for row in decisions["rows"]
    )


@pytest.mark.golden
def test_acdc_graph_supports_position_nodes_and_path_postprocess(tmp_path: Path) -> None:
    path = ROOT / "acdc_transformer_lens.yaml"
    config, issues = load_config(path)
    assert not issues and config is not None
    config.environment.runtime.cache_dir = str(tmp_path / "cache")
    config.environment.runtime.output_dir = str(tmp_path / "runs")
    config.steps[0].params["graph"]["position_embeddings"] = "include"
    config.steps[0].params["postprocess"] = "input_output_paths"
    result = execute(config, config_path=path)
    circuit = result.outputs["$steps.discover.circuit"].payload
    decisions = result.outputs["$steps.discover.decisions"].payload
    assert any(node["component"] == "position_embedding" for node in circuit["nodes"])
    assert decisions["final_edge_count"] <= decisions["search_final_edge_count"]
    assert decisions["search_final_edge_count"] <= decisions["initial_edge_count"]


@pytest.mark.golden
def test_acdc_transformer_lens_threshold_is_monotone(tmp_path: Path) -> None:
    path = ROOT / "acdc_transformer_lens.yaml"
    low, issues = load_config(path)
    assert not issues and low is not None
    high = low.model_copy(deep=True)
    low.environment.runtime.cache_dir = str(tmp_path / "low-cache")
    low.environment.runtime.output_dir = str(tmp_path / "low-runs")
    high.environment.runtime.cache_dir = str(tmp_path / "high-cache")
    high.environment.runtime.output_dir = str(tmp_path / "high-runs")
    high.steps[0].params["threshold"] = 1.0
    low_result = execute(low, config_path=path)
    high_result = execute(high, config_path=path)
    low_edges = low_result.outputs["$steps.discover.circuit"].payload["edges"]
    high_edges = high_result.outputs["$steps.discover.circuit"].payload["edges"]
    assert len(high_edges) <= len(low_edges)


@pytest.mark.golden
def test_dola_slice_tracks_dynamic_layers(tmp_path: Path) -> None:
    result = run("dola", tmp_path)
    ordinary = result.outputs["$steps.ordinary.generations"].payload
    baseline = result.outputs["$steps.baseline.results"].payload
    contrast = result.outputs["$steps.contrast.results"].payload
    assert ordinary["rows"][0]["generated_token_ids"] == baseline["rows"][0]["generated_token_ids"]
    assert baseline["rows"][0]["generated_token_count"] == 2
    assert sum(contrast["rows"][0]["premature_layer_counts"].values()) == 2


@pytest.mark.golden
def test_knowledge_neurons_slice_scores_aligned_interventions(tmp_path: Path) -> None:
    result = run("knowledge_neurons", tmp_path)
    baseline = result.outputs["$steps.baseline.scores"].payload["rows"]
    suppressed = result.outputs["$steps.suppressed.scores"].payload["rows"]
    assert len(baseline) == len(suppressed) == 4
    assert all(row["intervention_applied"] for row in suppressed)
    assert any(
        before["probability"] != after["probability"]
        for before, after in zip(baseline, suppressed, strict=True)
    )


@pytest.mark.golden
def test_knowledge_neurons_integration_batching_is_invariant(tmp_path: Path) -> None:
    path = ROOT / "knowledge_neurons.yaml"
    base, issues = load_config(path)
    assert not issues and base is not None
    unbatched = base.model_copy(deep=True)
    batched = base.model_copy(deep=True)
    unbatched.steps = unbatched.steps[:1]
    batched.steps = batched.steps[:1]
    unbatched.outputs = ["$steps.attribute.scores"]
    batched.outputs = ["$steps.attribute.scores"]
    unbatched.steps[0].params["integration_batch_size"] = 1
    batched.steps[0].params["integration_batch_size"] = 2
    unbatched.environment.runtime.cache_dir = str(tmp_path / "one-cache")
    unbatched.environment.runtime.output_dir = str(tmp_path / "one-runs")
    batched.environment.runtime.cache_dir = str(tmp_path / "two-cache")
    batched.environment.runtime.output_dir = str(tmp_path / "two-runs")
    one = execute(unbatched, config_path=path).outputs["$steps.attribute.scores"].payload
    two = execute(batched, config_path=path).outputs["$steps.attribute.scores"].payload
    assert len(one["records"]) == len(two["records"])
    for left, right in zip(one["records"], two["records"], strict=True):
        assert left["record_id"] == right["record_id"]
        assert left["layers"].keys() == right["layers"].keys()
        for layer in left["layers"]:
            assert torch.allclose(
                torch.tensor(left["layers"][layer]),
                torch.tensor(right["layers"][layer]),
                atol=1e-7,
                rtol=1e-6,
            )


@pytest.mark.golden
def test_fused_knowledge_neuron_selection_matches_dense_pipeline(
    tmp_path: Path,
) -> None:
    path = ROOT / "knowledge_neurons.yaml"
    base, issues = load_config(path)
    assert not issues and base is not None

    dense = base.model_copy(deep=True)
    dense.steps = dense.steps[:2]
    dense.outputs = ["$steps.select.selection"]
    dense.environment.runtime.cache_dir = str(tmp_path / "dense-cache")
    dense.environment.runtime.output_dir = str(tmp_path / "dense-runs")

    fused = base.model_copy(deep=True)
    fused.steps = fused.steps[:1]
    fused.steps[0].operator = "attribute_select_units"
    fused.steps[0].params["threshold_ratio"] = 0.2
    fused.outputs = ["$steps.attribute.selection"]
    fused.environment.runtime.cache_dir = str(tmp_path / "fused-cache")
    fused.environment.runtime.output_dir = str(tmp_path / "fused-runs")

    dense_selection = execute(dense, config_path=path).outputs["$steps.select.selection"].payload
    fused_selection = execute(fused, config_path=path).outputs["$steps.attribute.selection"].payload
    assert fused_selection == dense_selection


@pytest.mark.golden
def test_sneuron_slice_produces_selection_and_generation(tmp_path: Path) -> None:
    result = run("sneuron", tmp_path)
    selection = result.outputs["$steps.selection.selection"].payload
    generations = result.outputs["$steps.steer.generations"].payload
    assert any(selection["layers"].values())
    assert len(generations["rows"][0]["generated_token_ids"]) == 2
    assert generations["rows"][0]["intervention_forward_count"] == len(
        generations["rows"][0]["generated_token_ids"]
    )


@pytest.mark.golden
def test_causal_tracing_slice_has_signed_restoration_effects(tmp_path: Path) -> None:
    result = run("causal_tracing", tmp_path)
    trace = result.outputs["$steps.trace.trace"].payload["records"][0]
    assert len(trace["scans"]) == 3
    for scan in trace["scans"]:
        assert scan["indirect_effect"]
        assert all(
            effect == pytest.approx(restored - trace["corrupted_probability"])
            for restored_row, effect_row in zip(
                scan["restored_probability"],
                scan["indirect_effect"],
                strict=True,
            )
            for restored, effect in zip(restored_row, effect_row, strict=True)
        )
        assert all(
            layer_range["end"] - layer_range["start"] <= scan["window_size"]
            for layer_range in scan["restored_layer_ranges"]
        )


@pytest.mark.golden
def test_rome_transformers_slice_improves_target_and_is_rank_one(tmp_path: Path) -> None:
    result = run("rome_transformers", tmp_path)
    before_rows = result.outputs["$steps.before.evaluation"].payload["rows"]
    after_rows = result.outputs["$steps.after.evaluation"].payload["rows"]
    before = before_rows[0]["scores"][0]
    after = after_rows[0]["scores"][0]
    update = result.outputs["$steps.update.updates"].payload["updates"][0]
    assert update["rank"] == 1
    assert after["mean_nll"] < before["mean_nll"]
    cases = {
        row["group_values"]["evaluation_case"]
        for row in result.outputs["$steps.after.evaluation"].payload["rows"]
    }
    assert cases == {"rewrite", "paraphrase", "neighborhood"}
    before_neighborhood = next(
        row for row in before_rows if row["group_values"]["evaluation_case"] == "neighborhood"
    )
    after_neighborhood = next(
        row for row in after_rows if row["group_values"]["evaluation_case"] == "neighborhood"
    )
    assert (
        abs(
            after_neighborhood["scores"][0]["mean_nll"]
            - before_neighborhood["scores"][0]["mean_nll"]
        )
        < 0.05
    )


@pytest.mark.golden
def test_memit_slice_improves_batch_targets_and_preserves_order(tmp_path: Path) -> None:
    result = run("memit", tmp_path)
    before = result.outputs["$steps.before.evaluation"].payload["rows"]
    after = result.outputs["$steps.after.evaluation"].payload["rows"]
    updates = result.outputs["$steps.updates.updates"].payload
    assert updates["request_ids"] == ["edit-1", "edit-2"]
    assert len(updates["updates"]) == 2
    assert sum(row["scores"][0]["mean_nll"] for row in after) < sum(
        row["scores"][0]["mean_nll"] for row in before
    )


@pytest.mark.golden
def test_memit_request_reordering_preserves_aligned_updates(tmp_path: Path) -> None:
    path = ROOT / "memit.yaml"
    original, issues = load_config(path)
    assert not issues and original is not None
    reversed_config = original.model_copy(deep=True)
    original.steps = original.steps[1:4]
    reversed_config.steps = reversed_config.steps[1:4]
    original.outputs = ["$steps.updates.updates"]
    reversed_config.outputs = ["$steps.updates.updates"]
    cache = tmp_path / "cache"
    original.environment.runtime.cache_dir = str(cache)
    reversed_config.environment.runtime.cache_dir = str(cache)
    original.environment.runtime.output_dir = str(tmp_path / "original-runs")
    reversed_config.environment.runtime.output_dir = str(tmp_path / "reversed-runs")
    rows = (ROOT / "data" / "memit_edits.jsonl").read_text(encoding="utf-8").splitlines()
    reversed_data = tmp_path / "memit_edits_reversed.jsonl"
    reversed_data.write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
    reversed_config.environment.data["edits"].source = str(reversed_data)

    left = execute(original, config_path=path).outputs["$steps.updates.updates"].payload
    right = execute(reversed_config, config_path=path).outputs["$steps.updates.updates"].payload
    assert left["request_ids"] == list(reversed(right["request_ids"]))
    assert len(left["updates"]) == len(right["updates"])
    for left_update, right_update in zip(left["updates"], right["updates"], strict=True):
        assert left_update["parameter"] == right_update["parameter"]
        assert torch.allclose(
            torch.from_numpy(load_tensor_sidecar(left_update["delta"])),
            torch.from_numpy(load_tensor_sidecar(right_update["delta"])),
            atol=2e-5,
            rtol=2e-5,
        )
