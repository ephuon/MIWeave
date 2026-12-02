from __future__ import annotations

import re
from dataclasses import dataclass

_ENV_RE = re.compile(r"^\$env\.(model|models|tokenizer|data|assets)(?:\.([A-Za-z_][\w.-]*))?$")
_STEP_RE = re.compile(r"^\$steps\.([A-Za-z_][A-Za-z0-9_.-]*)\.([A-Za-z_][A-Za-z0-9_.-]*)$")


@dataclass(frozen=True)
class EnvironmentReference:
    kind: str
    name: str | None = None

    @property
    def raw(self) -> str:
        suffix = f".{self.name}" if self.name else ""
        return f"$env.{self.kind}{suffix}"


@dataclass(frozen=True)
class StepReference:
    step_id: str
    output_port: str

    @property
    def raw(self) -> str:
        return f"$steps.{self.step_id}.{self.output_port}"


Reference = EnvironmentReference | StepReference


def parse_reference(value: str) -> Reference:
    env_match = _ENV_RE.fullmatch(value)
    if env_match:
        kind, name = env_match.groups()
        if kind in {"models", "data", "assets"} and name is None:
            raise ValueError(f"{value!r} must select a named resource")
        if kind in {"model", "tokenizer"} and name is not None:
            raise ValueError(f"{value!r} may not have a resource name")
        return EnvironmentReference(kind, name)
    step_match = _STEP_RE.fullmatch(value)
    if step_match:
        return StepReference(*step_match.groups())
    raise ValueError(f"invalid Core IR reference: {value!r}")
