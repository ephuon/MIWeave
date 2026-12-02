from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from mi.operators.shared.params import (
    LayerList,
    PositiveInt,
    StrictParams,
    TokenSelectorParams,
)


class AttributeUnitsParams(StrictParams):
    component: Literal["mlp.post_activation"] = "mlp.post_activation"
    layers: LayerList = "all"
    token_selector: TokenSelectorParams | None = None
    objective: Literal["target_probability"] = "target_probability"
    method: Literal["integrated_gradients", "activation"] = "integrated_gradients"
    baseline: Literal["zero"] | None = None
    steps: Annotated[int, Field(ge=2)] | None = None
    integration_batch_size: PositiveInt | None = None
    integration_rule: Literal["riemann_right", "riemann_left"] | None = None
    emit_diagnostics: bool = False

    @model_validator(mode="after")
    def validate_method_options(self) -> AttributeUnitsParams:
        if self.method == "integrated_gradients":
            if self.baseline is None:
                self.baseline = "zero"
            if self.steps is None:
                self.steps = 20
            if self.integration_rule is None:
                self.integration_rule = "riemann_right"
        elif {
            "baseline",
            "steps",
            "integration_batch_size",
            "integration_rule",
        } & self.model_fields_set:
            raise ValueError("activation attribution does not accept integration parameters")
        return self
