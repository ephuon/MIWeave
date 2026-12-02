from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from mi.core.artifacts import LocalArtifactStore
from mi.core.progress import ProgressReporter
from mi.models.handle import ModelHandle
from mi.runtime.distributed import ParallelExecution
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.tokenizer import TokenizerHandle
from mi.runtime.toy import DatasetResource

T = TypeVar("T")


@dataclass
class ExecutionContext:
    config_path: Path
    model: ModelHandle
    tokenizer: TokenizerHandle
    datasets: dict[str, DatasetResource]
    assets: dict[str, Any]
    seed: int
    cache_dir: Path
    output_dir: Path
    artifact_store: LocalArtifactStore
    default_batch_size: int = 1
    model_runtime: ModelRuntime | None = None
    model_runtimes: dict[str, ModelRuntime] = field(default_factory=dict)
    progress: ProgressReporter = field(default_factory=ProgressReporter)
    parallel: ParallelExecution | None = None
    parallel_partial: bool = False

    def runtime_for_model(self, handle: ModelHandle) -> ModelRuntime:
        candidates = [self.model_runtime, *self.model_runtimes.values()]
        for runtime in candidates:
            if runtime is not None and runtime.handle.fingerprint == handle.fingerprint:
                return runtime
        for runtime in candidates:
            if runtime is None:
                continue
            try:
                return runtime.with_handle(handle)
            except ValueError:
                continue
        raise ValueError("model handle has no compatible loaded execution runtime")

    def seed_for(self, step_id: str, record_id: str | int = "", sample_index: int = 0) -> int:
        encoded = f"{self.seed}:{step_id}:{record_id}:{sample_index}".encode()
        return int.from_bytes(hashlib.sha256(encoded).digest()[:4], "big")

    def track(
        self,
        iterable: Iterable[T],
        *,
        label: str,
        total: int | None = None,
        unit: str = "items",
    ) -> Iterator[T]:
        return self.progress.track(iterable, label=label, total=total, unit=unit)
