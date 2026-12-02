from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from mi.core.schema import ParallelConfig
from mi.runtime.toy import DatasetResource

PARTITIONER_VERSION = "sha256-record-id-v1"
REDUCER_VERSION = "canonical-rank-order-v1"


@dataclass(frozen=True)
class ParallelExecution:
    mode: str
    devices: tuple[str, ...]
    rank: int
    local_rank: int
    world_size: int
    backend: str
    launcher: str
    exchange_dir: Path

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> str:
        return self.devices[self.local_rank]

    def barrier(self) -> None:
        torch.distributed.barrier()

    def broadcast_text(self, value: str | None, *, source: int = 0) -> str:
        values = [value]
        torch.distributed.broadcast_object_list(values, src=source)
        result = values[0]
        if not isinstance(result, str):
            raise RuntimeError("distributed string broadcast produced a non-string value")
        return result

    def step_dir(self, step_index: int, step_id: str) -> Path:
        safe_id = "".join(character if character.isalnum() else "_" for character in step_id)
        return self.exchange_dir / f"{step_index:04d}-{safe_id}"

    def manifest_payload(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "launcher": self.launcher,
            "backend": self.backend,
            "devices": list(self.devices),
            "world_size": self.world_size,
            "partitioner": PARTITIONER_VERSION,
            "reducer": REDUCER_VERSION,
        }


def backend_for(parallel: ParallelConfig) -> str:
    return {"cuda": "nccl", "npu": "hccl", "cpu": "gloo"}[parallel.device_type]


def external_launcher_environment(parallel: ParallelConfig) -> tuple[int, int, int] | None:
    names = ("RANK", "LOCAL_RANK", "WORLD_SIZE")
    present = [name in os.environ for name in names]
    if not any(present):
        return None
    if not all(present):
        missing = [name for name, exists in zip(names, present, strict=True) if not exists]
        raise ValueError(f"external launcher environment is incomplete; missing {missing}")
    try:
        rank, local_rank, world_size = (int(os.environ[name]) for name in names)
    except ValueError as exc:
        raise ValueError("RANK, LOCAL_RANK, and WORLD_SIZE must be integers") from exc
    if world_size != parallel.world_size:
        raise ValueError(
            f"external WORLD_SIZE={world_size} does not match configured devices "
            f"({parallel.world_size})"
        )
    if not 0 <= rank < world_size:
        raise ValueError("external RANK is outside WORLD_SIZE")
    if not 0 <= local_rank < len(parallel.devices):
        raise ValueError("external LOCAL_RANK does not select a configured device")
    return rank, local_rank, world_size


def bind_local_device(device: str) -> None:
    kind, raw_index = device.split(":", maxsplit=1)
    index = int(raw_index)
    if kind == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("configured CUDA data parallelism requires available CUDA devices")
        torch.cuda.set_device(index)
    elif kind == "npu":
        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_available():
            raise ValueError(
                "configured NPU data parallelism requires torch_npu and available NPUs"
            )
        npu.set_device(index)


def initialize_parallel(
    parallel: ParallelConfig,
    *,
    rank: int,
    local_rank: int,
    launcher: str,
    exchange_dir: Path | None = None,
) -> ParallelExecution:
    device = parallel.devices[local_rank]
    bind_local_device(device)
    backend = backend_for(parallel)
    torch.distributed.init_process_group(
        backend=backend,
        rank=rank,
        world_size=parallel.world_size,
    )
    if exchange_dir is None:
        proposed = tempfile.mkdtemp(prefix="mi-data-parallel-") if rank == 0 else None
        values = [proposed]
        torch.distributed.broadcast_object_list(values, src=0)
        exchange_dir = Path(str(values[0]))
    exchange_dir.mkdir(parents=True, exist_ok=True)
    execution = ParallelExecution(
        mode=parallel.mode,
        devices=tuple(parallel.devices),
        rank=rank,
        local_rank=local_rank,
        world_size=parallel.world_size,
        backend=backend,
        launcher=launcher,
        exchange_dir=exchange_dir.resolve(),
    )
    execution.barrier()
    return execution


def destroy_parallel(execution: ParallelExecution, *, remove_exchange: bool) -> None:
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    if remove_exchange and execution.exchange_dir.exists():
        shutil.rmtree(execution.exchange_dir, ignore_errors=True)


def record_owner(record_id: str | int, world_size: int) -> int:
    digest = hashlib.sha256(str(record_id).encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % world_size


def partition_dataset(dataset: DatasetResource, *, rank: int, world_size: int) -> DatasetResource:
    indices = [
        index
        for index, record in enumerate(dataset.records)
        if record_owner(record.get("id", index), world_size) == rank
    ]
    selected_records = [dataset.records[index] for index in indices]
    layouts = {
        record["id"]: dataset.layouts[record["id"]]
        for record in selected_records
        if record["id"] in dataset.layouts
    }
    return DatasetResource(
        name=dataset.name,
        records=selected_records,
        fingerprint=dataset.fingerprint,
        config=dataset.config,
        layouts=layouts,
    )


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_pickle(path: Path, payload: Any) -> None:
    """Write a trusted, process-local exchange payload without losing key types."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_bytes(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    os.replace(temporary, path)


def read_pickle(path: Path) -> Any:
    return pickle.loads(path.read_bytes())  # noqa: S301 - trusted per-run shared directory
