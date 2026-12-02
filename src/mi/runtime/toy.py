from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F

from mi.core.artifacts import stable_digest
from mi.core.schema import DatasetConfig
from mi.data.token_layout import TokenLayout, TokenSpan


class ToyTokenizer:
    def __init__(self, vocab_size: int = 64):
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.mask_token_id = 1
        self.special_tokens_map = {
            "pad_token": "<pad>",
            "eos_token": "<eos>",
            "mask_token": "<mask>",
        }
        self.fingerprint = stable_digest({"kind": "toy-tokenizer", "vocab": vocab_size})

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        values: list[int] = []
        cursor = 0
        while cursor < len(text):
            if text.startswith("<mask>", cursor):
                values.append(self.mask_token_id)
                cursor += len("<mask>")
                continue
            if text[cursor] == "<":
                end = text.find(">", cursor + 1)
                if end > cursor + 1 and text[cursor + 1 : end].isdigit():
                    token_id = int(text[cursor + 1 : end])
                    if 0 <= token_id < self.vocab_size:
                        values.append(token_id)
                        cursor = end + 1
                        continue
            encoded = text[cursor].encode("utf-8")
            values.extend(2 + (byte % (self.vocab_size - 2)) for byte in encoded)
            cursor += 1
        return values or [1]

    def decode(self, ids: list[int]) -> str:
        return " ".join(f"<{value}>" for value in ids)

    def get_vocab(self) -> dict[str, int]:
        return {f"<{value}>": value for value in range(self.vocab_size)}

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [f"<{value}>" for value in ids]

    def layout(
        self,
        text: str,
        *,
        subject: str | None = None,
        question: str | None = None,
    ) -> TokenLayout:
        ids = self.encode(text)
        spans: dict[str, tuple[TokenSpan, ...]] = {"prompt": (TokenSpan(0, len(ids), "prompt"),)}
        for role, needle in (("subject", subject), ("question", question)):
            if needle:
                start_char = text.find(needle)
                if start_char >= 0:
                    start = len(text[:start_char].encode("utf-8"))
                    end = start + len(needle.encode("utf-8"))
                    spans[role] = (TokenSpan(start, end, role),)
        return TokenLayout(
            tuple(ids),
            tuple(1 for _ in ids),
            tuple(f"<{value}>" for value in ids),
            spans=spans,
            prompt_length=len(ids),
        )


class NumericTokenizer(ToyTokenizer):
    """Strict whitespace tokenizer for generated modular-arithmetic models."""

    def __init__(self, vocab_size: int):
        super().__init__(vocab_size=vocab_size)
        self.fingerprint = stable_digest(
            {"kind": "numeric-tokenizer", "vocab": vocab_size, "equals": vocab_size - 1}
        )

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        pieces = text.split()
        if not pieces:
            raise ValueError("numeric tokenizer requires at least one token")
        values: list[int] = []
        for piece in pieces:
            if piece == "=":
                values.append(self.vocab_size - 1)
                continue
            try:
                value = int(piece)
            except ValueError as error:
                raise ValueError(
                    f"numeric tokenizer received a non-integer token: {piece}"
                ) from error
            if value < 0 or value >= self.vocab_size:
                raise ValueError(f"numeric tokenizer token is out of range: {value}")
            values.append(value)
        return values


class ToyBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_in = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.fc_out = nn.Linear(hidden_size * 2, hidden_size, bias=False)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        positions = torch.arange(
            1, hidden.shape[1] + 1, device=hidden.device, dtype=hidden.dtype
        ).view(1, -1, 1)
        causal_context = hidden.cumsum(dim=1) / positions
        attention_output = torch.tanh(self.attention(causal_context))
        residual = hidden + attention_output
        nonlinear = torch.relu(self.fc_in(residual))
        mlp_output = self.fc_out(nonlinear)
        output = residual + mlp_output
        return output, {
            "attention.output": attention_output,
            "mlp.input": residual,
            "mlp.nonlinearity_output": nonlinear,
            "mlp.post_activation": nonlinear,
            "mlp.output": mlp_output,
        }


class ToyLoReFT(nn.Module):
    """Low-rank representation edit using the LoReFT affine subspace formula."""

    def __init__(self, hidden_size: int, rank: int, *, generator: torch.Generator):
        super().__init__()
        if rank > hidden_size:
            raise ValueError("LoReFT rank exceeds hidden size")
        basis = torch.randn((rank, hidden_size), generator=generator)
        basis = torch.linalg.qr(basis.T, mode="reduced").Q.T.contiguous()
        rotation = nn.Linear(rank, hidden_size, bias=False)
        with torch.no_grad():
            rotation.weight.copy_(basis.T)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.rotation_layer = torch.nn.utils.parametrizations.orthogonal(rotation, "weight")
        self.learned_source = nn.Parameter(basis.clone())
        self.bias = nn.Parameter(torch.zeros(rank))

    @property
    def rotation(self) -> torch.Tensor:
        return cast(torch.Tensor, self.rotation_layer.weight).T

    def forward(self, hidden: torch.Tensor, positions: list[int]) -> torch.Tensor:
        if not positions:
            return hidden
        selected = hidden[:, positions, :]
        coordinates = F.linear(selected, self.learned_source, self.bias)
        projected = F.linear(selected, self.rotation)
        correction = F.linear(coordinates - projected, self.rotation.T)
        result = hidden.clone()
        result[:, positions, :] = selected + correction
        return result


class ToyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 16, layers: int = 3):
        super().__init__()
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(7)
        try:
            self.embedding = nn.Embedding(vocab_size, hidden_size)
            self.blocks = nn.ModuleList([ToyBlock(hidden_size) for _ in range(layers)])
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
            self.reft_overlays = nn.ModuleDict()
            self.reft_position_config: dict[str, tuple[int, int]] = {}
            self.reft_active_positions: dict[str, list[int]] | None = None
        finally:
            torch.random.set_rng_state(generator_state)
        self.config = {
            "model_type": "toy",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "num_hidden_layers": layers,
        }

    def configure_loreft(
        self,
        layers: list[int],
        rank: int,
        positions: dict[str, Any],
        *,
        seed: int,
    ) -> None:
        if self.reft_overlays:
            raise ValueError("ToyLM already has representation interventions")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        prefix = int(positions["prefix_count"])
        suffix = int(positions["suffix_count"])
        for layer in layers:
            if layer < 0 or layer >= len(self.blocks):
                raise ValueError(f"LoReFT layer out of range: {layer}")
            key = str(layer)
            attention = cast(nn.Linear, self.blocks[layer].attention)
            self.reft_overlays[key] = ToyLoReFT(attention.in_features, rank, generator=generator)
            self.reft_position_config[key] = (prefix, suffix)

    def _reft_positions(self, key: str, sequence_length: int) -> list[int]:
        if self.reft_active_positions is not None:
            return self.reft_active_positions.get(key, [])
        prefix, suffix = self.reft_position_config[key]
        positions = list(range(min(prefix, sequence_length)))
        suffix_start = max(len(positions), sequence_length - suffix)
        positions.extend(range(suffix_start, sequence_length))
        return positions

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        interventions: list[dict[str, Any]] | None = None,
        capture: bool = False,
    ) -> tuple[torch.Tensor, dict[tuple[str, int | None], torch.Tensor]]:
        hidden = self.embedding(input_ids)
        activations: dict[tuple[str, int | None], torch.Tensor] = {
            ("embedding.output", None): hidden
        }
        for layer, block in enumerate(self.blocks):
            hidden = self._apply_interventions(
                hidden, interventions or [], "layer.input", layer, input_ids.shape[1]
            )
            activations[("layer.input", layer)] = hidden
            hidden, internal = block(hidden)
            for component, value in internal.items():
                activations[(component, layer)] = value
            hidden = self._apply_interventions(
                hidden, interventions or [], "layer.output", layer, input_ids.shape[1]
            )
            key = str(layer)
            if key in self.reft_overlays:
                hidden = self.reft_overlays[key](
                    hidden, self._reft_positions(key, input_ids.shape[1])
                )
            activations[("layer.output", layer)] = hidden
        logits = self.lm_head(hidden)
        return logits, activations if capture else {}

    @staticmethod
    def _apply_interventions(
        hidden: torch.Tensor,
        interventions: list[dict[str, Any]],
        component: str,
        layer: int,
        prompt_length: int,
    ) -> torch.Tensor:
        result = hidden
        for plan in interventions:
            if plan.get("mode") == "conditional_direction":
                condition = plan["condition"]
                behavior = plan["behavior"]
                if condition["component"] == component and int(condition["layer"]) == layer:
                    state = plan["state"]
                    threshold = float(plan["threshold"])
                    if not state["evaluated"]:
                        direction = torch.as_tensor(
                            plan["condition_direction"], dtype=hidden.dtype, device=hidden.device
                        )
                        if direction.ndim == 2:
                            direction = direction.mean(0)
                        if direction.ndim != 1 or float(direction.norm()) == 0:
                            raise ValueError("condition direction must be a nonzero vector")
                        vector = result.mean(dim=(0, 1))
                        projector = torch.outer(direction, direction) / direction.dot(direction)
                        projected = torch.tanh(projector @ vector)
                        if float(projected.norm()) == 0.0:
                            raise ValueError("condition projection produced a zero vector")
                        score = float(F.cosine_similarity(vector, projected, dim=0).detach())
                        state.update(
                            {
                                "evaluated": True,
                                "raw_score": score,
                                "score": score,
                                "active": {
                                    "greater_than": score > threshold,
                                    "greater_or_equal": score >= threshold,
                                    "less_than": score < threshold,
                                    "less_or_equal": score <= threshold,
                                }[str(plan["comparator"])],
                            }
                        )
                    trace = plan.get("trace")
                    if isinstance(trace, list):
                        trace.append(
                            {
                                "record_id": plan.get("record_id"),
                                "return_index": plan.get("return_index"),
                                "forward_index": plan.get("forward_index"),
                                "raw_score": state["raw_score"],
                                "score": state["score"],
                                "threshold": threshold,
                                "active": bool(state["active"]),
                            }
                        )
                if (
                    behavior["component"] == component
                    and int(behavior["layer"]) == layer
                    and bool(plan.get("state", {}).get("active"))
                ):
                    direction = torch.as_tensor(
                        plan["behavior_direction"], dtype=hidden.dtype, device=hidden.device
                    )
                    if direction.ndim == 2:
                        direction = direction.mean(0)
                    if direction.ndim != 1 or direction.numel() != hidden.shape[-1]:
                        raise ValueError("behavior direction feature dimension does not match")
                    result = result.clone()
                    result[:, -1, :] += float(plan["strength"]) * direction
                continue
            if plan.get("component") != component or plan.get("layer") != layer:
                continue
            if plan.get("mode") == "unit":
                neurons = [int(value) for value in plan["neurons"]]
                if any(value < 0 or value >= result.shape[-1] for value in neurons):
                    raise ValueError("unit intervention neuron is out of range")
                tokens = plan.get("tokens", "all_valid")
                positions = (
                    list(range(prompt_length)) if tokens == "all_valid" else [prompt_length - 1]
                )
                result = result.clone()
                if plan["action"] == "zero":
                    for position in positions:
                        result[:, position, neurons] = 0
                elif plan["action"] == "scale":
                    for position in positions:
                        result[:, position, neurons] *= float(plan["factor"])
                else:
                    raise ValueError("unsupported unit intervention action")
                continue
            direction = torch.tensor(plan["direction"], dtype=hidden.dtype, device=hidden.device)
            scalar_direction = direction.ndim == 1
            if direction.ndim == 1:
                direction = direction.unsqueeze(0)
            configured_positions = plan.get("positions")
            positions = (
                list(range(prompt_length))
                if configured_positions is None
                else [int(value) for value in configured_positions if int(value) < prompt_length]
            )
            position_count = min(direction.shape[0], prompt_length)
            result = result.clone()
            if plan.get("mode") == "replace":
                result[:, :position_count, :] = direction[:position_count]
            elif plan.get("mode") == "project_out":
                unit = direction.mean(dim=0)
                unit = unit / unit.norm().clamp_min(1e-30)
                selected = result[:, positions, :]
                projection = torch.einsum("btd,d->bt", selected, unit)
                result[:, positions, :] = selected - projection.unsqueeze(-1) * unit
            elif scalar_direction:
                result[:, positions, :] += float(plan.get("strength", 1.0)) * direction[0]
            else:
                result[:, :position_count, :] += (
                    float(plan.get("strength", 1.0)) * direction[:position_count]
                )
        return result


@dataclass
class DatasetResource:
    name: str
    records: list[dict[str, Any]]
    fingerprint: str
    config: DatasetConfig
    layouts: dict[str | int, Any] = field(default_factory=dict)


def normalize_record(raw: dict[str, Any], config: DatasetConfig) -> dict[str, Any]:
    fields = config.fields or {}
    normalized: dict[str, Any] = {}
    for alias, source in fields.items():
        if source not in raw:
            raise ValueError(f"source field {source!r} is missing")
        normalized[alias] = raw[source]
    if config.pairing and config.pairing.mode == "paired":
        assert config.pairing.fields is not None
        normalized["input"] = {name: normalized[name] for name in config.pairing.fields}
    for group, source in config.groups.items():
        if source not in raw:
            raise ValueError(f"group field {source!r} is missing")
        normalized.setdefault("_groups", {})[group] = raw[source]
    normalized.setdefault("id", raw.get("id", stable_digest(raw)[:12]))
    return normalized


def dataset_fingerprint(records: list[dict[str, Any]]) -> str:
    return hashlib.sha256(repr(records).encode()).hexdigest()
