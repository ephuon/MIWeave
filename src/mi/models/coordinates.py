from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ModelComponent(StrEnum):
    EMBEDDING_OUTPUT = "embedding.output"
    TOKEN_EMBEDDING_OUTPUT = "token_embedding.output"
    POSITION_EMBEDDING_OUTPUT = "position_embedding.output"
    LAYER_INPUT = "layer.input"
    ATTENTION_INPUT = "attention.input"
    ATTENTION_LOGITS = "attention.logits"
    ATTENTION_PROBABILITIES = "attention.probabilities"
    ATTENTION_HEAD_RESULT = "attention.head_result"
    ATTENTION_OUTPUT = "attention.output"
    MLP_INPUT = "mlp.input"
    MLP_NONLINEARITY_OUTPUT = "mlp.nonlinearity_output"
    MLP_POST_ACTIVATION = "mlp.post_activation"
    MLP_OUTPUT = "mlp.output"
    LAYER_OUTPUT = "layer.output"
    MODEL_OUTPUT = "model.output"


class ModelParameterComponent(StrEnum):
    MLP_OUTPUT_PROJECTION = "mlp.output_projection"
    TOKEN_EMBEDDING = "token_embedding.weight"
    UNEMBEDDING = "unembedding.weight"


@dataclass(frozen=True)
class ModelCoordinate:
    component: ModelComponent
    layer: int | None = None
    head: int | None = None
    port: str | None = None
    feature: int | None = None
    position: int | None = None

    def __post_init__(self) -> None:
        layerless = {
            ModelComponent.EMBEDDING_OUTPUT,
            ModelComponent.TOKEN_EMBEDDING_OUTPUT,
            ModelComponent.POSITION_EMBEDDING_OUTPUT,
            ModelComponent.MODEL_OUTPUT,
        }
        if self.component in layerless:
            if self.layer is not None:
                raise ValueError(f"{self.component} does not take a block layer")
            if self.head is not None or self.port is not None:
                raise ValueError(f"{self.component} does not take head or port")
        elif self.layer is None or self.layer < 0:
            raise ValueError("block coordinates require a non-negative layer")
        if self.port is not None and self.component is not ModelComponent.ATTENTION_INPUT:
            raise ValueError("port is only valid for attention.input")
        if self.component is ModelComponent.ATTENTION_INPUT:
            if self.port not in {"q", "k", "v", "combined"}:
                raise ValueError("attention.input requires q, k, v, or combined port")
        elif self.head is not None and self.component not in {
            ModelComponent.ATTENTION_HEAD_RESULT,
            ModelComponent.ATTENTION_LOGITS,
            ModelComponent.ATTENTION_PROBABILITIES,
        }:
            raise ValueError("head is only valid for attention result/output coordinates")
        for name in ("head", "feature", "position"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.port is not None and not self.port:
            raise ValueError("port must not be empty")

    def to_dict(self) -> dict[str, str | int | None]:
        return {
            "component": self.component.value,
            "layer": self.layer,
            "head": self.head,
            "port": self.port,
            "feature": self.feature,
            "position": self.position,
        }

    @classmethod
    def from_value(cls, value: object) -> ModelCoordinate:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("model coordinate must be an object")
        try:
            component = ModelComponent(str(value["component"]))
            return cls(
                component=component,
                layer=value.get("layer"),
                head=value.get("head"),
                port=value.get("port"),
                feature=value.get("feature"),
                position=value.get("position"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid model coordinate") from error


@dataclass(frozen=True)
class ParameterCoordinate:
    component: ModelParameterComponent
    layer: int | None = None

    def __post_init__(self) -> None:
        layerless = {
            ModelParameterComponent.TOKEN_EMBEDDING,
            ModelParameterComponent.UNEMBEDDING,
        }
        if self.component in layerless and self.layer is not None:
            raise ValueError(f"{self.component} does not take a layer")
        if self.component not in layerless and (self.layer is None or self.layer < 0):
            raise ValueError("parameter layer must be non-negative")

    def to_dict(self) -> dict[str, str | int | None]:
        return {"component": self.component.value, "layer": self.layer}

    @classmethod
    def from_value(cls, value: object) -> ParameterCoordinate:
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("parameter coordinate must be an object")
        try:
            component = ModelParameterComponent(str(value["component"]))
            raw_layer = value.get("layer")
            layer = None if raw_layer is None else int(raw_layer)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid parameter coordinate") from error
        return cls(component, layer)


def repository_depth_to_coordinate(depth: int) -> ModelCoordinate:
    if depth < 0:
        raise ValueError("repository depth must be non-negative")
    if depth == 0:
        return ModelCoordinate(ModelComponent.EMBEDDING_OUTPUT)
    return ModelCoordinate(ModelComponent.LAYER_OUTPUT, depth - 1)


@dataclass(frozen=True)
class ModelCapabilities:
    supported_coordinates: frozenset[ModelComponent]
    supports_intermediate_logits: bool = False
    supports_kv_cache_intervention: bool = False
    supports_weight_updates: bool = False
    supports_mlp_unit_intervention: bool = False
    supports_attention_capture: bool = False
    supports_residual_intervention: bool = False
    supports_residual_writer_inventory: bool = False
    supports_output_projection: bool = False
    supports_attention_head_intervention: bool = False
    supports_checkpoint_restore: bool = False
    supports_representation_training: bool = False

    def require(self, coordinate: ModelCoordinate) -> None:
        if coordinate.component not in self.supported_coordinates:
            raise ValueError(f"unsupported model coordinate: {coordinate.component}")
