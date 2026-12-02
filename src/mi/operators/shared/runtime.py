from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from mi.models.handle import ModelHandle
from mi.operators.shared.inputs import _paper_unwrap, _unwrap
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime


def _model(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelHandle:
    value = _unwrap(inputs.get("model", ctx.model))
    if not isinstance(value, ModelHandle):
        raise TypeError("model input is not a ModelHandle")
    return value


def _runtime(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelRuntime:
    return ctx.runtime_for_model(_model(ctx, inputs))


@contextmanager
def _eval_mode(runtime: ModelRuntime) -> Iterator[None]:
    was_training = runtime.model.training
    runtime.model.eval()
    try:
        yield
    finally:
        runtime.model.train(was_training)


def _paper_model(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelHandle:
    value = _paper_unwrap(inputs.get("model", ctx.model))
    if not isinstance(value, ModelHandle):
        raise TypeError("model input is not a ModelHandle")
    return value


def _paper_runtime(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelRuntime:
    return ctx.runtime_for_model(_paper_model(ctx, inputs))


@contextmanager
def _model_scope(runtime: ModelRuntime, *, gradients: bool = False) -> Iterator[None]:
    model = runtime.model
    training = model.training
    flags = {name: value.requires_grad for name, value in model.named_parameters()}
    model.eval()
    try:
        if gradients:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        yield
    finally:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(flags[name])
            parameter.grad = None
        model.train(training)
