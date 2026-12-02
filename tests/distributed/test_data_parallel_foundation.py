from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest
from pydantic import ValidationError

from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry
from mi.runtime.distributed import external_launcher_environment, partition_dataset, record_owner
from mi.runtime.toy import DatasetResource


def _write_records(path: Path) -> None:
    records = [
        {"id": f"record-{index}", "input": text, "reference": text}
        for index, text in enumerate(("alpha", "beta", "gamma", "delta", "epsilon"))
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")


def _config(tmp_path: Path, *, parallel: bool) -> ExperimentConfig:
    data_path = tmp_path / "records.jsonl"
    _write_records(data_path)
    runtime: dict[str, object] = {
        "seed": 23,
        "device": "cpu",
        "dtype": "float32",
        "cache_dir": str(tmp_path / ("parallel-cache" if parallel else "single-cache")),
        "output_dir": str(tmp_path / ("parallel-runs" if parallel else "single-runs")),
    }
    if parallel:
        runtime["parallel"] = {
            "mode": "data_parallel",
            "devices": ["cpu:0", "cpu:1"],
        }
    return ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "distributed-generation"},
            "environment": {
                "model": {
                    "backend": "transformers",
                    "source": "builtin://tiny-gpt2",
                    "revision": "builtin-v1",
                },
                "tokenizer": {"source": "inherit"},
                "data": {
                    "items": {
                        "source": str(data_path),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input", "reference": "reference"},
                    }
                },
                "runtime": runtime,
            },
            "steps": [
                {
                    "id": "generate",
                    "operator": "generate_text",
                    "inputs": {"data": "$env.data.items"},
                    "params": {
                        "strategy": "greedy",
                        "max_new_tokens": 2,
                        "stop_on_eos": False,
                    },
                },
                {
                    "id": "evaluate",
                    "operator": "evaluate_generations",
                    "inputs": {
                        "generations": "$steps.generate.generations",
                        "data": "$env.data.items",
                    },
                    "params": {
                        "match": "exact",
                        "case_sensitive": True,
                        "strip_whitespace": False,
                    },
                },
            ],
            "outputs": ["$steps.generate.generations", "$steps.evaluate.metrics"],
        },
        strict=True,
    )


def _external_worker(
    local_rank: int, config_value: dict[str, object], config_path: str, port: int
) -> None:
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": "2",
        }
    )
    execute(
        ExperimentConfig.model_validate(config_value, strict=True),
        config_path=Path(config_path),
    )


def test_two_process_gloo_matches_single_process_full_dag(tmp_path: Path) -> None:
    single = execute(_config(tmp_path, parallel=False), config_path=tmp_path / "single.yaml")
    distributed = execute(_config(tmp_path, parallel=True), config_path=tmp_path / "parallel.yaml")
    assert distributed.outputs["$steps.generate.generations"].payload == single.outputs[
        "$steps.generate.generations"
    ].payload
    assert distributed.outputs["$steps.evaluate.metrics"].payload == single.outputs[
        "$steps.evaluate.metrics"
    ].payload
    manifest = json.loads(distributed.manifest_path.read_text(encoding="utf-8"))
    assert manifest["parallel_execution"]["backend"] == "gloo"
    assert manifest["parallel_execution"]["world_size"] == 2
    assert manifest["parallel_execution"]["launcher"] == "internal_spawn"
    cached = execute(_config(tmp_path, parallel=True), config_path=tmp_path / "parallel.yaml")
    assert cached.cache_hits == 2
    assert cached.outputs["$steps.generate.generations"].payload == distributed.outputs[
        "$steps.generate.generations"
    ].payload


def test_external_launcher_environment_runs_same_worker_path(tmp_path: Path) -> None:
    config = _config(tmp_path, parallel=True)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    import torch

    torch.multiprocessing.spawn(
        _external_worker,
        args=(config.model_dump(mode="json"), str(tmp_path / "external.yaml"), port),
        nprocs=2,
        join=True,
    )
    manifests = list((tmp_path / "parallel-runs").glob("*/manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["parallel_execution"]["launcher"] == "external_torchrun"


def test_associative_second_moment_matches_single_process(tmp_path: Path) -> None:
    single_config = _config(tmp_path, parallel=False)
    single_config.steps = [
        single_config.steps[0].model_copy(
            update={
                "id": "moment",
                "operator": "compute_activation_second_moment",
                "params": {
                    "component": "mlp.post_activation",
                    "layer": 0,
                    "sample_mode": "first",
                    "sample_size": 4,
                },
            }
        )
    ]
    single_config.outputs = ["$steps.moment.moment"]
    parallel_value = single_config.model_dump(mode="json")
    parallel_value["environment"]["runtime"]["parallel"] = {
        "mode": "data_parallel",
        "devices": ["cpu:0", "cpu:1"],
    }
    parallel_value["environment"]["runtime"]["cache_dir"] = str(
        tmp_path / "moment-parallel-cache"
    )
    parallel_value["environment"]["runtime"]["output_dir"] = str(
        tmp_path / "moment-parallel-runs"
    )
    parallel_config = ExperimentConfig.model_validate(parallel_value, strict=True)
    single = execute(single_config, config_path=tmp_path / "moment-single.yaml")
    distributed = execute(parallel_config, config_path=tmp_path / "moment-parallel.yaml")
    left = distributed.outputs["$steps.moment.moment"].payload
    right = single.outputs["$steps.moment.moment"].payload
    assert left["token_count"] == right["token_count"]
    assert left["layer"] == right["layer"]
    assert left["component"] == right["component"]
    import torch

    assert torch.allclose(
        torch.tensor(left["matrix"]), torch.tensor(right["matrix"]), rtol=1e-5, atol=1e-6
    )


def test_associative_activation_frequency_matches_single_process(tmp_path: Path) -> None:
    base = _config(tmp_path, parallel=False).model_dump(mode="json")
    records = [
        {
            "id": f"language-{index}",
            "input": text,
            "reference": text,
            "language": "en" if index % 2 == 0 else "fr",
        }
        for index, text in enumerate(("alpha", "beta", "gamma", "delta", "epsilon", "zeta"))
    ]
    Path(base["environment"]["data"]["items"]["source"]).write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    base["environment"]["data"]["items"]["fields"]["language"] = "language"
    base["environment"]["data"]["items"]["groups"] = {"language": "language"}
    base["steps"] = [
        {
            "id": "frequency",
            "operator": "compute_activation_frequency",
            "inputs": {"data": "$env.data.items"},
            "params": {
                "component": "mlp.post_activation",
                "layers": [0],
                "group_by": "language",
                "activation_threshold": 0.0,
            },
        }
    ]
    base["outputs"] = ["$steps.frequency.frequency"]
    single_config = ExperimentConfig.model_validate(base, strict=True)
    parallel_value = single_config.model_dump(mode="json")
    parallel_value["environment"]["runtime"]["parallel"] = {
        "mode": "data_parallel",
        "devices": ["cpu:0", "cpu:1"],
    }
    parallel_value["environment"]["runtime"]["cache_dir"] = str(
        tmp_path / "frequency-parallel-cache"
    )
    parallel_value["environment"]["runtime"]["output_dir"] = str(
        tmp_path / "frequency-parallel-runs"
    )
    parallel_config = ExperimentConfig.model_validate(parallel_value, strict=True)
    single = execute(single_config, config_path=tmp_path / "frequency-single.yaml")
    distributed = execute(parallel_config, config_path=tmp_path / "frequency-parallel.yaml")
    assert distributed.outputs["$steps.frequency.frequency"].payload == single.outputs[
        "$steps.frequency.frequency"
    ].payload


@pytest.mark.parametrize(
    "devices",
    [[], ["cuda:0"], ["cuda:0", "cuda:0"], ["cuda:0", "npu:1"]],
)
def test_parallel_device_schema_rejects_invalid_lists(
    tmp_path: Path, devices: list[str]
) -> None:
    value = _config(tmp_path, parallel=False).model_dump(mode="json")
    value["environment"]["runtime"]["parallel"] = {
        "mode": "data_parallel",
        "devices": devices,
    }
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(value, strict=True)


def test_parallel_runtime_device_must_match_device_list(tmp_path: Path) -> None:
    value = _config(tmp_path, parallel=False).model_dump(mode="json")
    value["environment"]["runtime"]["device"] = "npu"
    value["environment"]["runtime"]["parallel"] = {
        "mode": "data_parallel",
        "devices": ["cuda:0", "cuda:1"],
    }
    with pytest.raises(ValidationError, match="runtime.device"):
        ExperimentConfig.model_validate(value, strict=True)


def test_undeclared_operator_fails_distributed_static_preflight(tmp_path: Path) -> None:
    config = _config(tmp_path, parallel=True)
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("generate_text")
    assert definition is not None
    definition.parallel_strategy = None
    from mi.core.validation import static_validate

    issues = static_validate(config, registry, config_path=tmp_path / "config.yaml")
    assert any(issue.code == "MI-PARALLEL-001" for issue in issues)


def test_sha256_partitioner_is_complete_disjoint_and_preserves_fingerprint() -> None:
    records = [{"id": f"id-{index}"} for index in range(11)]
    dataset = DatasetResource("items", records, "global-fingerprint", config=None)  # type: ignore[arg-type]
    shards = [partition_dataset(dataset, rank=rank, world_size=3) for rank in range(3)]
    assigned = [record["id"] for shard in shards for record in shard.records]
    assert sorted(assigned) == sorted(record["id"] for record in records)
    assert len(assigned) == len(set(assigned))
    assert all(shard.fingerprint == dataset.fingerprint for shard in shards)
    assert all(
        record_owner(record["id"], 3) == rank
        for rank, shard in enumerate(shards)
        for record in shard.records
    )


def test_partitioner_allows_empty_ranks() -> None:
    record = {"id": "only-record"}
    dataset = DatasetResource("items", [record], "global-fingerprint", config=None)  # type: ignore[arg-type]
    shards = [partition_dataset(dataset, rank=rank, world_size=4) for rank in range(4)]
    assert sum(bool(shard.records) for shard in shards) == 1
    assert sum(len(shard.records) for shard in shards) == 1


def test_external_launcher_rejects_world_size_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parallel = _config(tmp_path, parallel=True).environment.runtime.parallel
    assert parallel is not None
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "3")
    with pytest.raises(ValueError, match="WORLD_SIZE"):
        external_launcher_environment(parallel)


def test_external_launcher_rejects_incomplete_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parallel = _config(tmp_path, parallel=True).environment.runtime.parallel
    assert parallel is not None
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    with pytest.raises(ValueError, match="incomplete"):
        external_launcher_environment(parallel)
