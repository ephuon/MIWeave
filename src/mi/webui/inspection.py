from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from mi.core.artifacts import LocalArtifactStore
from mi.core.errors import MIError
from mi.core.execution.context import _configure_runtime_reproducibility
from mi.core.progress import ProgressReporter
from mi.core.schema import ExperimentConfig
from mi.data.loading import validate_and_normalize_dataset
from mi.data.token_layout import TokenLayout
from mi.operators.observation.capture_activations.operator import capture_activations
from mi.operators.observation.capture_attention_maps.operator import capture_attention_maps
from mi.runtime.checksums import validate_file_checksum
from mi.runtime.context import ExecutionContext
from mi.runtime.datasets import explicit_span_fields, materialize_dataset_layouts
from mi.runtime.loading import load_model_runtime
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.toy import DatasetResource, dataset_fingerprint
from mi.webui.display import TokenDisplay, token_display

COMPONENTS = ("layer.output", "attention.output", "mlp.output")
# Model loading, RNG configuration and attention implementation changes are process-local.
_EXECUTION_LOCK = threading.RLock()


@dataclass(frozen=True)
class ExperimentRecord:
    path: Path
    run_id: str
    config: ExperimentConfig
    config_path: Path
    model_fingerprint: str
    tokenizer_fingerprint: str

    @classmethod
    def open(cls, path: Path) -> ExperimentRecord:
        path = path.expanduser().resolve()
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema_version") != "mi.core/v1":
            raise ValueError("Select an MIWeave mi.core/v1 manifest.json")
        snapshot = value.get("resolved_config")
        if not isinstance(snapshot, dict):
            raise ValueError("The manifest is missing its resolved_config snapshot")
        config = ExperimentConfig.model_validate(
            {key: item for key, item in snapshot.items() if key != "_resolved_paths"},
            strict=True,
        )
        required = ("run_id", "config_path", "model_fingerprint", "tokenizer_fingerprint")
        if any(not isinstance(value.get(key), str) or not value[key] for key in required):
            raise ValueError("Manifest missing run ID, config path, or model/tokenizer identity")
        config_path = Path(value["config_path"])
        if not config_path.is_absolute():
            raise ValueError("The manifest config_path must be absolute")
        # The resolved snapshot is authoritative, even if its original YAML was removed.
        if any(not Path(item.source).is_absolute() for item in config.environment.data.values()):
            raise ValueError("Dataset paths in the snapshot must be resolved absolute paths")
        return cls(
            path, value["run_id"], config, config_path,
            value["model_fingerprint"], value["tokenizer_fingerprint"],
        )

    def read_dataset(self, name: str) -> tuple[list[dict[str, Any]], str]:
        if name not in self.config.environment.data:
            raise ValueError(f"Unknown dataset: {name}")
        config = self.config.environment.data[name]
        source = Path(config.source)
        digest = validate_file_checksum(source, config.checksum)
        records, issues = validate_and_normalize_dataset(
            name=name, config=config, source=source, config_path=self.config_path,
        )
        if issues:
            raise MIError(issues)
        # Detect changes while loading, including datasets without a declared checksum.
        if validate_file_checksum(source, config.checksum) != digest:
            raise ValueError("The dataset changed while reading. Reopen it")
        return records, digest


@dataclass
class Observation:
    layout: TokenLayout
    positions: list[int]
    activations: dict[str, np.ndarray]
    attention: np.ndarray | None
    metadata: dict[str, Any]
    attention_note: str
    display: TokenDisplay | None = None

    def rms(self, component: str) -> np.ndarray:
        # Widen for the reduction; retain the signed original vectors for the detail view.
        values = self.activations[component].astype(np.float64)
        return np.sqrt(np.mean(values * values, axis=-1))


class Inspector:
    """One local user's current manifest, selected dataset and in-memory observation."""

    def __init__(self, *, device: str | None = None):
        self.device_override = device
        self.experiment: ExperimentRecord | None = None
        self.runtime: ModelRuntime | None = None
        self.result: Observation | None = None
        self.dataset_name: str | None = None
        self.records: list[dict[str, Any]] = []
        self.dataset_checksum: str | None = None

    def close(self) -> None:
        with _EXECUTION_LOCK:
            self.clear()
            self.runtime = None
            self.experiment = None
            self.dataset_name = None
            self.records = []
            self.dataset_checksum = None

    def clear(self) -> None:
        with _EXECUTION_LOCK:
            self.result = None

    def open(self, path: Path) -> ExperimentRecord:
        with _EXECUTION_LOCK:
            self.close()
            self.experiment = ExperimentRecord.open(path)
            return self.experiment

    def select_dataset(self, name: str) -> list[dict[str, Any]]:
        with _EXECUTION_LOCK:
            self.clear()
            self.dataset_name = None
            self.records = []
            self.dataset_checksum = None
            if self.experiment is None:
                raise ValueError("Open an experiment record first")
            records, digest = self.experiment.read_dataset(name)
            self.records, self.dataset_checksum = records, digest
            self.dataset_name = name
            return self.records

    def _load_runtime(self) -> ModelRuntime:
        assert self.experiment is not None
        if self.runtime is not None:
            return self.runtime
        environment = self.experiment.config.environment.model_copy(deep=True)
        original_parallel = environment.runtime.parallel
        environment.models = {}
        environment.assets = {}
        environment.runtime.parallel = None
        if self.device_override is not None:
            environment.runtime.device = self.device_override
        elif original_parallel is not None:
            environment.runtime.device = original_parallel.devices[0]
        _configure_runtime_reproducibility(environment.runtime)
        runtime = load_model_runtime(environment)
        if runtime.handle.fingerprint != self.experiment.model_fingerprint:
            raise ValueError(
                "Model identity does not match the recorded run. "
                "Check weights, revision, precision, and environment"
            )
        if runtime.tokenizer.fingerprint != self.experiment.tokenizer_fingerprint:
            raise ValueError("Tokenizer identity does not match the recorded run")
        self.runtime = runtime
        return runtime

    def observe(self, index: int, member: str | None = None) -> Observation:
        with _EXECUTION_LOCK:
            self.clear()
            experiment = self.experiment
            if experiment is None or self.dataset_name is None:
                raise ValueError("Select an experiment and dataset first")
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(
                self.records
            ):
                raise ValueError("Select a valid sample")
            current, digest = experiment.read_dataset(self.dataset_name)
            if digest != self.dataset_checksum:
                raise ValueError("The dataset changed after selection. Reopen it")
            record = current[index]
            config = experiment.config.environment.data[self.dataset_name]
            paired = isinstance(record["input"], dict)
            if paired:
                if member not in record["input"]:
                    raise ValueError("Paired input requires a valid member")
                if "input_ids" in record:
                    raise ValueError("Paired input requires token IDs inside each member")
            elif member is not None:
                raise ValueError("A single input cannot specify a paired member")
            runtime = self._load_runtime()
            layouts = materialize_dataset_layouts(
                [record], dataset_config=config,
                tokenizer_config=experiment.config.environment.tokenizer,
                tokenizer=runtime.tokenizer,
                span_fields=explicit_span_fields(experiment.config).get(
                    self.dataset_name, frozenset(),
                ),
            )
            chunks = layouts[record["id"]]
            if paired:
                chunks = chunks[member]
            if len(chunks) != 1 or chunks[0].chunk_count != 1:
                raise ValueError("Multi-chunk input is not supported. Select a complete input")
            layout = chunks[0]
            positions = list(layout.valid_positions)
            if not positions:
                raise ValueError("The sample has no valid tokens")
            data = DatasetResource(
                self.dataset_name, [record], dataset_fingerprint([record]), config,
                {record["id"]: (layout,)},
            )
            # Capture operators consume a context but do not persist their outputs here.
            # Any future operator side effects remain confined to this disposable directory.
            with TemporaryDirectory(prefix="mi-observe-") as directory:
                root = Path(directory)
                context = ExecutionContext(
                    config_path=experiment.config_path, model=runtime.handle,
                    tokenizer=runtime.tokenizer, datasets={self.dataset_name: data}, assets={},
                    seed=experiment.config.environment.runtime.seed,
                    cache_dir=root, output_dir=root, artifact_store=LocalArtifactStore(root),
                    model_runtime=runtime, progress=ProgressReporter(enabled=False),
                )
                layers = list(range(runtime.num_layers))
                captured = capture_activations(
                    context, {"data": data},
                    {"components": list(COMPONENTS), "layers": layers,
                     "tokens": {"mode": "all_valid"}},
                    "webui_capture",
                )["activations"].payload["rows"]
                activations = {
                    component: np.asarray(
                        [row["values"] for row in captured if row["component"] == component],
                        dtype=np.float32,
                    ).reshape(len(layers), len(positions), -1)
                    for component in COMPONENTS
                }
                del captured
                attention: np.ndarray | None = None
                attention_note = (
                    "This adapter does not support attention capture. "
                    "All three output activation views remain available."
                )
                supports_attention = runtime.capabilities.supports_attention_capture
                if supports_attention:
                    maps = capture_attention_maps(
                        context, {"data": data},
                        {"layers": layers, "quantity": "probabilities", "head_reduction": "none"},
                        "webui_attention",
                    )["maps"].payload["rows"]
                    attention = np.stack([
                        np.asarray(row["values"], dtype=np.float32)[:, positions][:, :, positions]
                        for row in maps
                    ])
                    # These supported attention implementations are decoder-only.
                    invalid = np.triu(np.ones((len(positions), len(positions)), dtype=bool), k=1)
                    attention[:, :, invalid] = np.nan
                    attention_note = (
                        "Toy attention is synthetic demonstration data."
                        if runtime.handle.identity.backend == "toy"
                        else "Attention is collected separately with temporary eager attention; "
                        "original settings are restored."
                    )
            original_runtime = experiment.config.environment.runtime
            metadata = {
                "run_id": experiment.run_id,
                "manifest": str(experiment.path),
                "observation": (
                    "Base model / original input / read-only recollection "
                    "(original steps are not executed)"
                ),
                "collected_at": datetime.now(UTC).isoformat(),
                "dataset": self.dataset_name,
                "record_id": record["id"], "member": member,
                "dataset_checksum": digest,
                "dataset_version": (
                    "Declared checksum verified" if config.checksum
                    else "No recorded checksum; consistency with the run cannot be verified"
                ),
                "model_fingerprint": runtime.handle.fingerprint,
                "tokenizer_fingerprint": runtime.tokenizer.fingerprint,
                "device": str(runtime.device), "dtype": str(runtime.dtype),
                "recorded_device": original_runtime.device,
                "device_override": self.device_override,
                "recorded_parallel": original_runtime.parallel is not None,
                "activation_attention_implementation": getattr(
                    getattr(runtime.model, "config", None), "_attn_implementation", None,
                ),
                "attention_implementation": (
                    "toy-synthetic" if runtime.handle.identity.backend == "toy"
                    else "eager" if supports_attention else None
                ),
                "truncated": layout.truncated,
                "original_length": layout.original_length,
            }
            self.result = Observation(
                layout, positions, activations, attention, metadata, attention_note,
                token_display(
                    record["input"][member] if paired else record["input"],
                    layout, runtime.tokenizer,
                    add_special_tokens=config.tokenization.special_tokens == "tokenizer_default",
                ),
            )
            return self.result
