from __future__ import annotations

import os
import shutil
import socket
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from mi.core.execution.parallel.merge import _artifact_payload, _artifacts_from_payload
from mi.core.schema import ExperimentConfig, ParallelConfig
from mi.operators.registry import (
    OperatorRegistry,
    build_default_registry,
)
from mi.runtime.distributed import (
    atomic_write_pickle,
    destroy_parallel,
    external_launcher_environment,
    initialize_parallel,
    read_pickle,
)

if TYPE_CHECKING:
    from ..runner import RunResult


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _internal_parallel_worker(
    local_rank: int,
    config_payload: dict[str, Any],
    config_path: str,
    exchange_dir: str,
    master_port: int,
) -> None:
    from ..runner import _execute_once

    config = ExperimentConfig.model_validate(config_payload, strict=True)
    parallel_config = config.environment.runtime.parallel
    assert parallel_config is not None
    local_device = parallel_config.devices[local_rank]
    if local_device.startswith("cpu:"):
        local_device = "cpu"
    os.environ.update(
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(master_port),
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(parallel_config.world_size),
            "MI_LOCAL_DEVICE": local_device,
        }
    )
    execution = initialize_parallel(
        parallel_config,
        rank=local_rank,
        local_rank=local_rank,
        launcher="internal_spawn",
        exchange_dir=Path(exchange_dir),
    )
    try:
        result = _execute_once(
            config,
            config_path=Path(config_path),
            registry=build_default_registry(),
            parallel=execution,
        )
        if execution.is_rank0:
            atomic_write_pickle(
                execution.exchange_dir / "launch-result.pkl",
                {
                    "manifest_path": str(result.manifest_path),
                    "run_id": result.run_id,
                    "cache_hits": result.cache_hits,
                    "outputs": _artifact_payload(result.outputs),
                },
            )
    finally:
        destroy_parallel(execution, remove_exchange=False)


def _launch_parallel(
    config: ExperimentConfig,
    *,
    config_path: Path,
    registry: OperatorRegistry | None,
    parallel_config: ParallelConfig,
) -> RunResult:
    from ..runner import RunResult, _execute_once

    external = external_launcher_environment(parallel_config)
    if external is not None:
        rank, local_rank, _ = external
        local_device = parallel_config.devices[local_rank]
        os.environ["MI_LOCAL_DEVICE"] = "cpu" if local_device.startswith("cpu:") else local_device
        execution = initialize_parallel(
            parallel_config,
            rank=rank,
            local_rank=local_rank,
            launcher="external_torchrun",
        )
        try:
            return _execute_once(
                config,
                config_path=config_path,
                registry=registry or build_default_registry(),
                parallel=execution,
            )
        finally:
            destroy_parallel(execution, remove_exchange=rank == 0)
    if registry is not None:
        raise ValueError(
            "internal data-parallel spawn does not accept a process-local custom registry"
        )
    exchange = Path(tempfile.mkdtemp(prefix="mi-launch-"))
    try:
        torch.multiprocessing.spawn(
            _internal_parallel_worker,
            args=(
                config.model_dump(mode="json"),
                str(config_path),
                str(exchange),
                _free_local_port(),
            ),
            nprocs=parallel_config.world_size,
            join=True,
        )
        result_payload = read_pickle(exchange / "launch-result.pkl")
        return RunResult(
            str(result_payload["run_id"]),
            _artifacts_from_payload(result_payload["outputs"]),
            Path(result_payload["manifest_path"]),
            int(result_payload["cache_hits"]),
        )
    finally:
        shutil.rmtree(exchange, ignore_errors=True)
