import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import mi.core.execution.context as context_module
import mi.core.execution.parallel.launch as launch
import mi.core.execution.parallel.merge as merge
import mi.core.execution.parallel.strategies as strategies
import mi.core.execution.persistence as persistence
import mi.core.execution.runner as runner
from mi.core.artifacts import Artifact, ArtifactProvenance
from mi.core.errors import MIError, ValidationIssue, ValidationPhase
from mi.core.execution.parallel.dispatch import _distributed_step
from mi.core.executor import execute
from mi.core.schema import ParallelConfig
from mi.core.validation import PreflightResult
from mi.operators.registry import ParallelStrategy
from mi.runtime.toy import DatasetResource
from tests.fixtures.validation import _config, _registry, _write_jsonl


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("failure", [False, True])
def test_external_launch_destroys_group_on_success_and_failure(
    tmp_path, monkeypatch, rank, failure
):
    config = _config(tmp_path / "data.jsonl")
    config.environment.runtime.parallel = ParallelConfig(
        mode="data_parallel", devices=["cpu:0", "cpu:1"]
    )
    execution = SimpleNamespace(is_rank0=rank == 0)
    events = []
    sentinel = object()
    error = RuntimeError("worker sentinel")
    monkeypatch.setenv("MI_LOCAL_DEVICE", "previous")
    monkeypatch.setattr(launch, "external_launcher_environment", lambda _: (rank, rank, 2))

    def initialize(value, **kwargs):
        assert value is config.environment.runtime.parallel
        assert kwargs == {"rank": rank, "local_rank": rank, "launcher": "external_torchrun"}
        events.append("initialize")
        return execution

    def run(candidate, **kwargs):
        assert candidate is config and kwargs["parallel"] is execution
        assert launch.os.environ["MI_LOCAL_DEVICE"] == "cpu"
        events.append("execute")
        if failure:
            raise error
        return sentinel

    def destroy(value, **kwargs):
        assert value is execution and kwargs == {"remove_exchange": rank == 0}
        events.append("destroy")

    monkeypatch.setattr(launch, "initialize_parallel", initialize)
    monkeypatch.setattr(runner, "_execute_once", run)
    monkeypatch.setattr(launch, "destroy_parallel", destroy)
    if failure:
        with pytest.raises(RuntimeError) as caught:
            execute(config, config_path=tmp_path / "config.yaml")
        assert caught.value is error
    else:
        assert execute(config, config_path=tmp_path / "config.yaml") is sentinel
    assert events == ["initialize", "execute", "destroy"]
    # Existing launcher semantics leave the selected local device bound.
    assert launch.os.environ["MI_LOCAL_DEVICE"] == "cpu"


@pytest.mark.parametrize("failure", [False, True])
def test_internal_spawn_protocol_and_exchange_cleanup(tmp_path, monkeypatch, failure):
    config = _config(tmp_path / "data.jsonl")
    config.environment.runtime.parallel = ParallelConfig(
        mode="data_parallel", devices=["cpu:0", "cpu:1"]
    )
    monkeypatch.setattr(launch, "external_launcher_environment", lambda _: None)
    monkeypatch.setattr(launch, "_free_local_port", lambda: 12345)
    make_temporary = launch.tempfile.mkdtemp
    monkeypatch.setattr(
        launch.tempfile, "mkdtemp", lambda **kwargs: make_temporary(dir=tmp_path, **kwargs)
    )
    error = RuntimeError("spawn sentinel")
    exchanges = []

    def spawn(worker, *, args, nprocs, join):
        assert worker is launch._internal_parallel_worker
        payload, path, exchange_dir, port = args
        assert payload == config.model_dump(mode="json")
        assert path == str(tmp_path / "config.yaml") and port == 12345
        assert nprocs == 2 and join is True
        exchange = Path(exchange_dir)
        assert exchange.is_dir()
        exchanges.append(exchange)
        if failure:
            (exchange / "partial.bin").write_bytes(b"partial")
            raise error
        launch.atomic_write_pickle(
            exchange / "launch-result.pkl",
            {
                "run_id": "sentinel",
                "manifest_path": str(tmp_path / "manifest.json"),
                "cache_hits": 2,
                "outputs": {},
            },
        )

    monkeypatch.setattr(launch.torch.multiprocessing, "spawn", spawn)
    if failure:
        with pytest.raises(RuntimeError) as caught:
            execute(config, config_path=tmp_path / "config.yaml")
        assert caught.value is error
    else:
        result = execute(config, config_path=tmp_path / "config.yaml")
        assert result.run_id == "sentinel" and result.cache_hits == 2 and result.outputs == {}
        assert result.manifest_path == tmp_path / "manifest.json"
    assert len(exchanges) == 1 and not exchanges[0].exists()


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("failure", [False, True])
def test_internal_worker_publishes_only_rank0_and_always_destroys_group(
    tmp_path, monkeypatch, rank, failure
):
    config = _config(tmp_path / "data.jsonl")
    config.environment.runtime.parallel = ParallelConfig(
        mode="data_parallel", devices=["cpu:0", "cpu:1"]
    )
    for key in [
        "MASTER_ADDR",
        "MASTER_PORT",
        "RANK",
        "LOCAL_RANK",
        "WORLD_SIZE",
        "MI_LOCAL_DEVICE",
    ]:
        monkeypatch.setenv(key, "before")
    execution = SimpleNamespace(is_rank0=rank == 0, exchange_dir=tmp_path)
    events = []
    error = RuntimeError("worker sentinel")

    def initialize(value, **kwargs):
        assert value == config.environment.runtime.parallel
        assert kwargs == {
            "rank": rank,
            "local_rank": rank,
            "launcher": "internal_spawn",
            "exchange_dir": tmp_path,
        }
        events.append("initialize")
        return execution

    def run(value, **kwargs):
        assert value.model_dump(mode="json") == config.model_dump(mode="json")
        assert kwargs["parallel"] is execution
        events.append("execute")
        if failure:
            raise error
        return SimpleNamespace(
            outputs={}, run_id="worker", cache_hits=3, manifest_path=tmp_path / "manifest.json"
        )

    def publish(path, payload):
        assert path == tmp_path / "launch-result.pkl"
        assert payload == {
            "outputs": {},
            "run_id": "worker",
            "cache_hits": 3,
            "manifest_path": str(tmp_path / "manifest.json"),
        }
        events.append("publish")

    def destroy(value, **kwargs):
        assert value is execution and kwargs == {"remove_exchange": False}
        events.append("destroy")

    monkeypatch.setattr(launch, "initialize_parallel", initialize)
    monkeypatch.setattr(runner, "_execute_once", run)
    monkeypatch.setattr(launch, "atomic_write_pickle", publish)
    monkeypatch.setattr(launch, "destroy_parallel", destroy)
    args = (
        rank,
        config.model_dump(mode="json"),
        str(tmp_path / "config.yaml"),
        str(tmp_path),
        12345,
    )
    if failure:
        with pytest.raises(RuntimeError) as caught:
            launch._internal_parallel_worker(*args)
        assert caught.value is error
    else:
        launch._internal_parallel_worker(*args)
    assert events == ["initialize", "execute"] + (
        ["publish"] if rank == 0 and not failure else []
    ) + ["destroy"]
    assert launch.os.environ["RANK"] == str(rank)
    assert launch.os.environ["LOCAL_RANK"] == str(rank)
    assert launch.os.environ["WORLD_SIZE"] == "2"
    assert launch.os.environ["MASTER_ADDR"] == "127.0.0.1"
    assert launch.os.environ["MASTER_PORT"] == "12345"
    assert launch.os.environ["MI_LOCAL_DEVICE"] == "cpu"


@pytest.mark.parametrize("fault", ["retry", "rename", "manifest"])
def test_persistence_publication_retries_and_cleans_temporary_files(tmp_path, monkeypatch, fault):
    artifact = Artifact("MetricTable", {"rows": [{"score": 1}]}, "step", "op")
    manifest = {"run_id": "run"}
    events = []
    rename = persistence.os.rename
    write = Path.write_text

    def rename_with_failure(source, target):
        events.append("rename")
        assert (Path(source) / "outputs/000.json").is_file()
        assert (Path(source) / "manifest.json").is_file()
        if fault == "rename" or events.count("rename") < 3:
            raise PermissionError("rename sentinel")
        return rename(source, target)

    def write_with_failure(path, *args, **kwargs):
        if fault == "manifest" and path.name == "manifest.json":
            raise OSError("manifest sentinel")
        return write(path, *args, **kwargs)

    delays = []
    monkeypatch.setattr(persistence.os, "rename", rename_with_failure)
    monkeypatch.setattr(persistence.time, "sleep", delays.append)
    monkeypatch.setattr(Path, "write_text", write_with_failure)
    if fault == "retry":
        path = persistence._persist_run(
            SimpleNamespace(output_dir=tmp_path),
            run_id="run",
            selected={"output": artifact},
            manifest=manifest,
        )
        assert path == tmp_path / "run/manifest.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved == manifest
        assert (
            json.loads((tmp_path / "run/outputs/000.json").read_text(encoding="utf-8"))
            == artifact.to_dict()
        )
        assert delays == [0.02, 0.04]
    else:
        with pytest.raises(OSError, match=f"{fault} sentinel"):
            persistence._persist_run(
                SimpleNamespace(output_dir=tmp_path),
                run_id="run",
                selected={"output": artifact},
                manifest=manifest,
            )
        assert not (tmp_path / "run").exists()
        assert delays == ([0.02, 0.04, 0.06, 0.08] if fault == "rename" else [])
    assert events.count("rename") == {"retry": 3, "rename": 5, "manifest": 0}[fault]
    assert artifact.storage_location == str(tmp_path / "run/outputs/000.json")
    assert not list(tmp_path.glob(".tmp-*"))


@pytest.mark.parametrize(
    "operator,strategy,partial",
    [
        ("record", ParallelStrategy.RECORD_MAP, False),
        ("compute_activation_second_moment", ParallelStrategy.ASSOCIATIVE_REDUCE, True),
        ("fit_contrastive_pca_direction", ParallelStrategy.GATHER_THEN_FINALIZE, True),
        ("build_contrastive_mean_direction", ParallelStrategy.GATHER_THEN_FINALIZE, True),
        ("select_activation_change_units", ParallelStrategy.ASSOCIATIVE_REDUCE, False),
        ("eap.discover_circuit", ParallelStrategy.CUSTOM_SYNCHRONIZED, False),
        ("state", ParallelStrategy.REPLICATED_STATE_CHANGE, False),
        ("global", ParallelStrategy.GATHER_THEN_FINALIZE, False),
    ],
)
def test_strategy_failure_restores_partial_flag_and_does_not_publish(
    tmp_path, monkeypatch, operator, strategy, partial
):
    events = []
    parallel = SimpleNamespace(
        is_rank0=True,
        rank=0,
        world_size=1,
        step_dir=lambda *_: tmp_path / "exchange",
        barrier=lambda: events.append("barrier"),
    )
    context = SimpleNamespace(parallel=parallel, parallel_partial=False)
    data = DatasetResource(
        "data",
        [{"id": "one", "input": "prompt"}],
        "fingerprint",
        _config(tmp_path / "data.jsonl").environment.data["items"],
        {"one": object()},
    )
    inputs = {"data": data}
    error = RuntimeError("strategy sentinel")

    def implementation(ctx, values, params, step_id):
        assert ctx is context and values == inputs and step_id == "step"
        assert ctx.parallel_partial is partial
        events.append("implementation")
        raise error

    monkeypatch.setattr(strategies, "_shard_inputs", lambda *_: (inputs, True))
    definition = SimpleNamespace(parallel_strategy=strategy, implementation=implementation)
    with pytest.raises(RuntimeError) as caught:
        _distributed_step(
            context,
            step_index=1,
            definition=definition,
            step=SimpleNamespace(id="step", operator=operator),
            resolved_inputs=inputs,
            runtime_params={},
            provenance=ArtifactProvenance(),
        )
    assert caught.value is error
    assert context.parallel_partial is False
    assert events == ["barrier", "implementation"]
    assert list((tmp_path / "exchange").iterdir()) == []


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("cacheable", [False, True])
def test_replicated_state_returns_local_objects_without_deserialization(
    tmp_path, monkeypatch, rank, cacheable
):
    events = []
    parallel = SimpleNamespace(
        is_rank0=rank == 0,
        rank=rank,
        step_dir=lambda *_: tmp_path / "exchange",
        barrier=lambda: events.append("barrier"),
    )
    context = SimpleNamespace(parallel=parallel)
    artifact = Artifact("MetricTable", {"rows": []}, "step", "state", cacheable=cacheable)
    local = {"metrics": artifact}
    definition = SimpleNamespace(
        parallel_strategy=ParallelStrategy.REPLICATED_STATE_CHANGE, implementation=lambda *_: local
    )
    monkeypatch.setattr(strategies, "_validate_step_outputs", lambda value, **_: value)

    def publish(path, payload):
        assert path == tmp_path / "exchange/result.pkl"
        assert payload == {"metrics": artifact.to_dict()}
        events.append("publish")

    monkeypatch.setattr(strategies, "atomic_write_pickle", publish)

    def unexpected(*_):
        raise AssertionError("replicated state must keep each rank's local object")

    monkeypatch.setattr(strategies, "read_pickle", unexpected)
    result = _distributed_step(
        context,
        step_index=1,
        definition=definition,
        step=SimpleNamespace(id="step", operator="state"),
        resolved_inputs={},
        runtime_params={},
        provenance=ArtifactProvenance(),
    )
    assert result is local and result["metrics"] is artifact
    assert events == ["barrier"] + (["publish"] if rank == 0 and cacheable else []) + ["barrier"]


@pytest.mark.parametrize("values,expected", [([2, 2], 2), ([2, 3], 5)])
def test_merge_count_preserves_equal_value_shortcut(values, expected):
    assert merge._merge_values(values, field_name="metrics.count", order={}) == expected


def test_merge_rows_preserves_dataset_order_and_does_not_mutate_inputs():
    values = [[{"id": "z"}, {"id": "b"}], [{"id": "a"}, {"id": "x"}]]
    snapshot = json.dumps(values)
    result = merge._merge_values(values, field_name="rows", order={"b": 0, "a": 1})
    assert [row["id"] for row in result] == ["b", "a", "x", "z"]
    assert json.dumps(values) == snapshot


@pytest.mark.parametrize("values,field", [([{"a": 1}, {"b": 2}], "keys"), (["a", "b"], "field")])
def test_merge_rejects_incompatible_rank_payloads(values, field):
    with pytest.raises(ValueError, match=field):
        merge._merge_values(values, field_name="metrics", order={})


@pytest.mark.parametrize("missing", ["issues", "resolved", "model_runtime"])
def test_incomplete_preflight_creates_no_context_or_directories(tmp_path, monkeypatch, missing):
    config = _config(tmp_path / "data.jsonl")
    prepared = PreflightResult([], resolved={}, model_runtime=object())
    if missing == "issues":
        prepared.issues = [ValidationIssue("MI-TEST-001", ValidationPhase.RUNTIME, "sentinel")]
    else:
        setattr(prepared, missing, None)

    def unexpected(*args, **kwargs):
        raise AssertionError("incomplete preflight cannot load another runtime")

    monkeypatch.setattr(context_module, "load_model_runtime", unexpected)
    with pytest.raises(ValueError, match="prepared preflight result is incomplete"):
        context_module.build_context(config, tmp_path / "config.yaml", prepared=prepared)
    assert not (tmp_path / "cache").exists() and not (tmp_path / "output").exists()


@pytest.mark.parametrize(
    "failure,code,phase",
    [
        ("implementation", "MI-RUN-001", ValidationPhase.RUNTIME),
        ("ports", "MI-OUTPUT-003", ValidationPhase.OUTPUT),
    ],
)
def test_failed_step_keeps_error_context_and_never_publishes_cache_or_manifest(
    tmp_path, monkeypatch, failure, code, phase
):
    data = tmp_path / "data.jsonl"
    _write_jsonl(data, [{"id": "one", "input": "prompt"}])
    config = _config(data)
    registry = _registry()
    error = RuntimeError("implementation sentinel")

    def implementation(*args):
        if failure == "implementation":
            raise error
        return {}

    definition = registry.get("generate_text")
    assert definition is not None
    definition.implementation = implementation
    monkeypatch.setattr(runner, "install_builtin_implementations", lambda _: None)
    with pytest.raises(MIError) as caught:
        execute(config, config_path=tmp_path / "config.yaml", registry=registry)
    assert len(caught.value.issues) == 1
    issue = caught.value.issues[0]
    assert (issue.code, issue.phase, issue.step_id, issue.operator) == (
        code,
        phase,
        "method",
        "generate_text",
    )
    if failure == "implementation":
        assert caught.value.__cause__ is error
        assert issue.message == "implementation sentinel"
    else:
        assert issue.observed == {"missing": ["generations"], "extra": []}
    assert not any(p.is_file() for p in (tmp_path / "cache").rglob("*"))
    assert list((tmp_path / "output").iterdir()) == []
