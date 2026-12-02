from pathlib import Path

import numpy as np
import pytest
import yaml

from mi.core.executor import execute
from mi.core.validation import load_config
from tests.fixtures.models import _tiny_bert_snapshot, _tiny_gemma_snapshot, _tiny_llama_snapshot
from tests.fixtures.resources import grokking_resources, sha256_file, write_example_records

ROOT = Path(__file__).resolve().parents[3]
_sha256 = sha256_file
write_reduced_resource = write_example_records


def run_config(path):
    config, issues = load_config(path)
    assert not issues
    return execute(config, config_path=path)


def test_bias_neurons_tiny_example_dag(
    tmp_path: Path,
) -> None:
    experiment_root = tmp_path / "experiment"
    model = tmp_path / "tiny-bert"
    _tiny_bert_snapshot(model)
    data_a = tmp_path / "demographic-a.jsonl"
    data_b = tmp_path / "demographic-b.jsonl"
    write_reduced_resource("data.l3_bias_neurons_demographic_a", data_a)
    write_reduced_resource("data.l3_bias_neurons_demographic_b", data_b)

    config = yaml.safe_load(
        (ROOT / "reproduce/bias_neurons" / "bias_neurons.yaml").read_text(encoding="utf-8")
    )
    config["environment"]["model"].update({"source": str(model), "revision": None})
    for name, path in (("demographic_a", data_a), ("demographic_b", data_b)):
        config["environment"]["data"][name]["source"] = str(path)
        config["environment"]["data"][name]["checksum"] = f"sha256:{_sha256(path)}"
    config["environment"]["runtime"].update(
        {
            "device": "cpu",
            "cache_dir": str(experiment_root / "cache" / "bias"),
            "output_dir": str(experiment_root / "runs" / "l3_bias_neurons"),
        }
    )
    config_path = experiment_root / "configs" / "l3_bias_neurons.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    result = run_config(config_path)
    assert set(result.outputs) == set(config["outputs"])
    check_bias_neurons(result)


def test_concept_depth_tiny_example_dag(
    tmp_path: Path,
) -> None:
    experiment_root = tmp_path / "experiment"
    model = tmp_path / "tiny-gemma"
    _tiny_gemma_snapshot(model)
    data = tmp_path / "concept-depth.jsonl"
    write_reduced_resource("data.l3_concept_depth_concept_examples", data)

    config = yaml.safe_load(
        (ROOT / "reproduce/concept_depth" / "concept_depth_repository_variant.yaml").read_text(
            encoding="utf-8"
        )
    )
    config["environment"]["model"].update({"source": str(model), "revision": None})
    config["environment"]["data"]["concept_examples"].update(
        {"source": str(data), "checksum": f"sha256:{_sha256(data)}"}
    )
    config["environment"]["runtime"].update(
        {
            "device": "cpu",
            "dtype": "float32",
            "cache_dir": str(experiment_root / "cache" / "concept-depth"),
            "output_dir": str(experiment_root / "runs" / "l3_concept_depth"),
        }
    )
    config_path = experiment_root / "configs" / "l3_concept_depth.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    result = run_config(config_path)
    assert set(result.outputs) == set(config["outputs"])
    check_concept_depth(result)


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_latent_language_tiny_example_dag(tmp_path: Path, dtype: str) -> None:
    experiment_root = tmp_path / "experiment"
    model = tmp_path / "tiny-llama"
    _tiny_llama_snapshot(model)
    data = tmp_path / "latent-language.jsonl"
    write_reduced_resource("data.l3_llm_latent_language_translation_and_cloze", data)

    config = yaml.safe_load(
        (ROOT / "reproduce/llm_latent_language" / "llm_latent_language.yaml").read_text(
            encoding="utf-8"
        )
    )
    config["environment"]["model"].update({"source": str(model), "revision": None})
    config["environment"]["data"]["translation_and_cloze"].update(
        {"source": str(data), "checksum": f"sha256:{_sha256(data)}"}
    )
    config["environment"]["runtime"].update(
        {
            "device": "cpu",
            "dtype": dtype,
            "cache_dir": str(experiment_root / "cache" / "latent-language"),
            "output_dir": str(experiment_root / "runs" / "l3_llm_latent_language"),
        }
    )
    config_path = experiment_root / "configs" / "l3_llm_latent_language.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    result = run_config(config_path)
    assert set(result.outputs) == set(config["outputs"])
    check_latent_language(result)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_systematic_outliers_tiny_example_dag(
    tmp_path: Path,
    dtype: str,
) -> None:
    experiment_root = tmp_path / "experiment"
    model = tmp_path / "tiny-llama"
    _tiny_llama_snapshot(model)
    data = tmp_path / "systematic-outliers.jsonl"
    write_reduced_resource("data.l3_systematic_outliers_analysis_prompts", data)

    config = yaml.safe_load(
        (ROOT / "reproduce/systematic_outliers" / "systematic_outliers.yaml").read_text(
            encoding="utf-8"
        )
    )
    config["environment"]["model"].update({"source": str(model), "revision": None})
    config["environment"]["data"]["analysis_prompts"].update(
        {"source": str(data), "checksum": f"sha256:{_sha256(data)}"}
    )
    config["environment"]["runtime"].update(
        {
            "device": "cpu",
            "dtype": dtype,
            "cache_dir": str(experiment_root / "cache" / "systematic-outliers"),
            "output_dir": str(experiment_root / "runs" / "l3_systematic_outliers"),
        }
    )
    for step in config["steps"]:
        if step["id"] == "capture_attention_probabilities":
            step["params"]["layers"] = [0, 1]
    config_path = experiment_root / "configs" / "l3_systematic_outliers.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    result = run_config(config_path)
    assert set(result.outputs) == set(config["outputs"])
    check_systematic_outliers(result)
    cached = run_config(config_path)
    assert cached.cache_hits == len(config["steps"])
    assert {key: value.fingerprint for key, value in result.outputs.items()} == {
        key: value.fingerprint for key, value in cached.outputs.items()
    }


def test_grokking_tiny_example_dag(tmp_path):
    paths = grokking_resources(tmp_path / "resources")
    config = yaml.safe_load(
        (ROOT / "reproduce/grokking_progress_measures/grokking_progress_measures.yaml").read_text(
            encoding="utf-8"
        )
    )
    env = config["environment"]
    env["model"].update(
        source=str(paths["model"]), revision="sha256:" + sha256_file(paths["model"])
    )
    for spec, path in [
        (env["data"]["modular_addition"], paths["data"]),
        (env["assets"]["mainline_checkpoints"], paths["checkpoints"]),
        (env["assets"]["mod113_fourier_basis"], paths["basis"]),
    ]:
        spec.update(source=str(path), checksum="sha256:" + sha256_file(path))
    env["runtime"].update(
        device="cpu", cache_dir=str(tmp_path / "cache"), output_dir=str(tmp_path / "run")
    )
    path = tmp_path / "grokking.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = run_config(path)
    assert set(result.outputs) == set(config["outputs"])
    check_grokking(result)


def check_bias_neurons(result):
    for step in ("baseline_a", "baseline_b", "zero_a", "zero_b", "double_a", "double_b"):
        payload = result.outputs[f"$steps.{step}.scores"].payload
        assert payload["metrics"] == ["probability"]
        assert len(payload["rows"]) == 8
        assert all(0 <= row["probability"] <= 1 for row in payload["rows"])
    selection = result.outputs["$steps.select_bias_neurons.selection"].payload
    assert selection["component"] == "mlp.post_activation"


def check_concept_depth(result):
    from tests.fixtures.resources import example_records

    records = example_records("data.l3_concept_depth_concept_examples")
    labels = {r["id"]: r["label"] for r in records if r["probe_split"] != "train"}
    rows = result.outputs["$steps.train_layer_probes.predictions"].payload["rows"]
    assert len(rows) == 14  # Seven held-out records at each of two layers.
    assert {(r["record_id"], r["layer"]) for r in rows} == {
        (record, layer) for record in labels for layer in (0, 1)
    }
    for row in rows:
        assert row["component"] == "mlp.input"
        assert row["true_label"] == labels[row["record_id"]]
        assert sum(row["probabilities"].values()) == pytest.approx(1.0)
        assert row["predicted_label"] in [0, 1]
    probes = result.outputs["$steps.train_layer_probes.probes"].payload["items"]
    assert len(probes) == 2
    assert {p["feature_size"] for p in probes} == {16}


def check_latent_language(result):
    payload = result.outputs["$steps.project_latent_vocabulary.projections"].payload
    assert payload["component"] == "layer.output"
    assert len(payload["rows"]) == 32
    assert {r["layer"] for r in payload["rows"]} == {0, 1}
    for row in payload["rows"]:
        tokens = row["top_tokens"]
        assert len(tokens) == 10
        assert [t["rank"] for t in tokens] == list(range(1, 11))
        assert len({t["token_id"] for t in tokens}) == 10
        assert [t["probability"] for t in tokens] == sorted(
            [t["probability"] for t in tokens], reverse=True
        )
        assert all(np.isfinite(t["logit"]) and 0 <= t["probability"] <= 1 for t in tokens)
        assert 0 <= row["entropy_bits"] <= np.log2(64)
        assert set(row["candidate_masses"]) == {"english", "target_language"}
        assert all(0 <= p <= 1 for p in row["candidate_masses"].values())


def check_systematic_outliers(result):
    assert len(result.outputs) == 4
    for artifact in result.outputs.values():
        payload = artifact.payload
        assert "rows" in payload
        for row in payload["rows"]:
            assert row["layer"] in (0, 1)
            for value in row.values():
                if isinstance(value, float):
                    assert np.isfinite(value)


def check_grokking(result):
    payload = result.outputs["$steps.measure_grokking.measures"].payload
    assert payload["operation"] == "modular_addition"
    assert payload["modulus"] == 113
    rows = payload["rows"]
    measures = {
        "loss",
        "accuracy",
        "weight_l2",
        "restricted_loss",
        "restricted_accuracy",
        "excluded_loss",
        "excluded_accuracy",
        "trig_loss",
        "trig_accuracy",
        "fourier_embedding_norm",
        "fourier_neuron_energy",
        "logit_frequency_coefficient",
    }
    assert len(rows) == 48
    assert {(r["checkpoint_step"], r["split"], r["measure"]) for r in rows} == {
        (step, split, measure)
        for step in (0, 100)
        for split in ("train", "test")
        for measure in measures
    }
    values = {(r["checkpoint_step"], r["split"], r["measure"]): r["value"] for r in rows}
    for row in rows:
        assert np.isfinite(row["value"])
        if row["measure"].endswith("accuracy"):
            assert 0 <= row["value"] <= 1
        else:
            assert row["value"] >= 0
    for step in (0, 100):
        for split in ("train", "test"):
            for metric in ("loss", "accuracy"):
                assert (
                    values[step, split, "restricted_" + metric]
                    == values[step, split, "trig_" + metric]
                )
