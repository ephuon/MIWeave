from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from typing import Any

import torch


def _digest_json(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


def state_dict_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str(tuple(tensor.shape)).encode())
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelIdentity:
    source: str
    revision: str
    architecture: str
    backend: str
    dtype: str
    config_digest: str
    weight_digest: str

    @property
    def fingerprint(self) -> str:
        return _digest_json(asdict(self))


@dataclass(frozen=True)
class ModelHandle:
    identity: ModelIdentity
    runtime_key: str
    parent_fingerprint: str | None = None
    applied_update_fingerprint: str | None = None
    _model: torch.nn.Module | None = None

    @property
    def fingerprint(self) -> str:
        return _digest_json(
            {
                "identity": asdict(self.identity),
                "parent": self.parent_fingerprint,
                "update": self.applied_update_fingerprint,
            }
        )

    @property
    def model(self) -> torch.nn.Module:
        if self._model is None:
            raise RuntimeError("model handle is detached from its runtime model")
        return self._model

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        *,
        source: str,
        revision: str,
        backend: str,
        architecture: str | None = None,
        runtime_config: dict[str, Any] | None = None,
    ) -> ModelHandle:
        architecture = architecture or type(model).__name__
        config = getattr(model, "config", {})
        if hasattr(config, "to_dict"):
            config = config.to_dict()
        if runtime_config:
            config = {"model": config, "runtime": runtime_config}
        identity = ModelIdentity(
            source=source,
            revision=revision,
            architecture=architecture,
            backend=backend,
            dtype=str(next(model.parameters()).dtype),
            config_digest=_digest_json(config),
            weight_digest=state_dict_digest(model),
        )
        return cls(identity, identity.fingerprint[:16], _model=model)

    def clone_with_model(self, model: torch.nn.Module, update_fingerprint: str) -> ModelHandle:
        identity = replace(self.identity, weight_digest=state_dict_digest(model))
        return ModelHandle(
            identity=identity,
            runtime_key=f"{self.runtime_key}-{update_fingerprint[:8]}",
            parent_fingerprint=self.fingerprint,
            applied_update_fingerprint=update_fingerprint,
            _model=model,
        )


@contextmanager
def reversible_parameter_patch(
    handle: ModelHandle, updates: dict[str, torch.Tensor]
) -> Iterator[torch.nn.Module]:
    model = handle.model
    parameters = dict(model.named_parameters())
    originals: dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, delta in updates.items():
                if name not in parameters:
                    raise ValueError(f"unknown model parameter: {name}")
                parameter = parameters[name]
                if tuple(parameter.shape) != tuple(delta.shape):
                    raise ValueError(f"shape mismatch for {name}")
                originals[name] = parameter.detach().clone()
                parameter.add_(delta.to(parameter.device, parameter.dtype))
        yield model
    finally:
        with torch.no_grad():
            for name, original in originals.items():
                parameters[name].copy_(original)


def clone_model(handle: ModelHandle) -> torch.nn.Module:
    return deepcopy(handle.model)
