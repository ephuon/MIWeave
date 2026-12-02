from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ExperimentMetadata(StrictModel):
    name: str = Field(min_length=1, max_length=128)
    description: str = Field(default="", max_length=4096)
    tags: list[str] = Field(default_factory=list, max_length=32)

    @field_validator("tags")
    @classmethod
    def unique_tags(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("experiment tags must be unique")
        if any(not tag or len(tag) > 64 for tag in value):
            raise ValueError("each experiment tag must contain 1-64 characters")
        return value


class ModelConfig(StrictModel):
    backend: str = Field(min_length=1)
    source: str = Field(min_length=1)
    revision: str | None = None
    trust_remote_code: bool = False
    config_overrides: dict[str, bool | int | float | str] = Field(default_factory=dict)
    attention_implementation: Literal["eager", "sdpa", "flash_attention_2"] | None = None
    layer_norm_implementation: Literal["native", "legacy_tf"] = "native"

    @model_validator(mode="after")
    def validate_transformers_compatibility(self) -> ModelConfig:
        if self.backend != "transformers" and (
            self.attention_implementation is not None or self.layer_norm_implementation != "native"
        ):
            raise ValueError(
                "attention_implementation and non-native layer_norm_implementation "
                "require backend='transformers'"
            )
        return self


class TokenizerConfig(StrictModel):
    source: str | None = "inherit"
    revision: str | None = "inherit"
    max_length: int | None = Field(default=None, gt=0)
    padding_side: Literal["left", "right"] = "right"
    truncation_side: Literal["left", "right"] = "right"


class PairingConfig(StrictModel):
    mode: Literal["paired", "labeled"]
    fields: list[str] | None = None
    field: str | None = None

    @model_validator(mode="after")
    def validate_mode(self) -> PairingConfig:
        if self.mode == "paired":
            if self.field is not None or self.fields is None or len(self.fields) != 2:
                raise ValueError("paired mode requires exactly two fields and no field")
            if len(set(self.fields)) != 2:
                raise ValueError("paired fields must differ")
        elif self.fields is not None or not self.field:
            raise ValueError("labeled mode requires field and no fields")
        return self


class OverflowConfig(StrictModel):
    mode: Literal["error", "truncate", "chunk"] = "error"
    overlap_tokens: int = Field(default=0, ge=0)


class TokenizationConfig(StrictModel):
    special_tokens: Literal["tokenizer_default", "none"] = "tokenizer_default"
    padding: Literal["none", "max_length"] = "none"
    overflow: OverflowConfig = Field(default_factory=OverflowConfig)


class DatasetConfig(StrictModel):
    source: str = Field(min_length=1)
    revision: str | None = None
    checksum: str | None = None
    loader: str = Field(min_length=1)
    split: str | None = None
    fields: dict[str, str] | None = None
    pairing: PairingConfig | None = None
    tokenization: TokenizationConfig = Field(default_factory=TokenizationConfig)
    groups: dict[str, str] = Field(default_factory=dict)


class AssetConfig(StrictModel):
    kind: str = Field(min_length=1)
    source: str = Field(min_length=1)
    revision: str | None = None
    checksum: str | None = None


class ParallelConfig(StrictModel):
    mode: Literal["data_parallel"]
    devices: list[str] = Field(min_length=2)

    @field_validator("devices")
    @classmethod
    def validate_devices(cls, value: list[str]) -> list[str]:
        parsed: list[tuple[str, int]] = []
        for device in value:
            parts = device.split(":")
            if len(parts) != 2 or parts[0] not in {"cuda", "npu", "cpu"}:
                raise ValueError(
                    "parallel devices must be indexed CUDA, NPU, or test-only CPU devices"
                )
            try:
                index = int(parts[1])
            except ValueError as exc:
                raise ValueError("parallel device indices must be integers") from exc
            if index < 0:
                raise ValueError("parallel device indices must be non-negative")
            parsed.append((parts[0], index))
        kinds = {kind for kind, _ in parsed}
        if len(kinds) != 1:
            raise ValueError("parallel devices must all have the same device type")
        if len(value) != len(set(value)):
            raise ValueError("parallel devices must be unique")
        return value

    @property
    def world_size(self) -> int:
        return len(self.devices)

    @property
    def device_type(self) -> str:
        return self.devices[0].split(":", maxsplit=1)[0]


class RuntimeConfig(StrictModel):
    seed: int = Field(default=0, ge=0, le=4_294_967_295)
    device: str = "auto"
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    default_batch_size: int = Field(default=1, gt=0)
    num_workers: int = Field(default=0, ge=0)
    deterministic: bool = False
    cache_dir: str = "./.mi_cache"
    output_dir: str | None = None
    allow_network: bool = False
    parallel: ParallelConfig | None = None

    @model_validator(mode="after")
    def validate_parallel_device(self) -> RuntimeConfig:
        if self.parallel is None:
            return self
        expected = self.parallel.device_type
        if self.device not in {"auto", expected}:
            raise ValueError(
                "runtime.device must be 'auto' or the unindexed parallel device type "
                f"{expected!r}"
            )
        return self


class EnvironmentConfig(StrictModel):
    model: ModelConfig
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    data: dict[str, DatasetConfig] = Field(min_length=1)
    assets: dict[str, AssetConfig] = Field(default_factory=dict)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)


ReferenceValue = str | list[str]


class StepConfig(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.-]*$")
    operator: str = Field(min_length=1)
    inputs: dict[str, ReferenceValue] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentConfig(StrictModel):
    schema_version: Literal["mi.core/v1"]
    experiment: ExperimentMetadata
    environment: EnvironmentConfig
    steps: list[StepConfig] = Field(min_length=1)
    outputs: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_identifiers(self) -> ExperimentConfig:
        ids = [step.id for step in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step ids must be globally unique")
        if len(self.outputs) != len(set(self.outputs)):
            raise ValueError("top-level outputs must not repeat")
        return self
