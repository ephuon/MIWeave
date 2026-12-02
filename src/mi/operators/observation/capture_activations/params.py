from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from mi.operators.shared.params import (
    LayerList,
    StrictParams,
    TokenSelectorParams,
    _unique,
)


class CaptureActivationsParams(StrictParams):
    components: list[
        Literal[
            "embedding.output",
            "layer.input",
            "mlp.input",
            "attention.output",
            "mlp.nonlinearity_output",
            "mlp.post_activation",
            "mlp.output",
            "layer.output",
        ]
    ]
    layers: LayerList = "all"
    tokens: TokenSelectorParams | None = None
    token_selector: TokenSelectorParams | None = None
    token_annotations: list[str] = Field(default_factory=list)
    input_member: str | None = None
    label_value: str | int | bool | None = None
    emit_diagnostics: bool = False

    @field_validator("components", "token_annotations")
    @classmethod
    def unique_lists(cls, value: list[Any], info: Any) -> list[Any]:
        if not value and info.field_name == "components":
            raise ValueError("components must not be empty")
        return _unique(value, info.field_name)

    @field_validator("layers")
    @classmethod
    def valid_layers(cls, value: LayerList) -> LayerList:
        if isinstance(value, list):
            if not value:
                raise ValueError("layers must not be empty")
            _unique(value, "layers")
        return value

    @model_validator(mode="after")
    def selector_aliases_do_not_conflict(self) -> CaptureActivationsParams:
        if self.tokens is not None and self.token_selector is not None:
            raise ValueError("use either tokens or token_selector, not both")
        return self
