"""Repository-faithful Systematic Outliers measurements.

This module deliberately does not import the pinned paper checkout.  It is a
small, side-effect free implementation of the four measurements in its
``pos_*`` entry points.  The public helper is useful to the cloud runner and
also makes the exact measurement contract testable without a campaign file.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

_MODULES = ("down_proj", "up_proj", "gate_proj", "q_proj", "k_proj", "v_proj", "o_proj")


class _RedPajama:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        # Keeping offsets rather than all 5GB of text gives exactly the same
        # record selection while making the helper usable outside the campaign.
        self.offsets: list[int] = []
        with self.path.open("rb") as f:
            while True:
                p = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(p)
        if len(self.offsets) < 500:
            raise ValueError("RedPajama export must contain at least 500 records")

    def texts(self, indices: list[int]) -> list[str]:
        result: list[str] = []
        with self.path.open("rb") as f:
            for i in indices:
                f.seek(self.offsets[i])
                obj = json.loads(f.readline())
                if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
                    raise ValueError("RedPajama record has no text field")
                result.append(obj["text"])
        return result


def _sequences(
    tokenizer: Any, data: _RedPajama, rng: np.random.RandomState, n: int, seqlen: int, device: Any
) -> list[torch.Tensor]:
    # The upstream invokes get_data repeatedly.  np.random.choice therefore
    # advances one shared stream; this is intentionally not reseeded here.
    ids = rng.choice(len(data.offsets), 500, replace=False).tolist()
    text = "\n\n".join(data.texts(ids))
    encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids
    if encoded.numel() < n * seqlen:
        raise ValueError(f"sample has {encoded.numel()} tokens; need {n * seqlen}")
    return [
        encoded[:, i * seqlen : (i + 1) * seqlen].to(device).reshape(1, seqlen) for i in range(n)
    ]


def _layers(model: Any) -> Any:
    blocks = getattr(getattr(model, "model", None), "layers", None)
    if blocks is None:
        raise ValueError("Systematic Outliers currently requires a Llama-style model.model.layers")
    return blocks


def _call(model: Any, tokens: torch.Tensor) -> Any:
    with torch.no_grad():
        return model(tokens)


def _cpu64(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().double().numpy()


def _layer_stage(
    model: Any,
    tokenizer: Any,
    data: _RedPajama,
    rng: np.random.RandomState,
    device: Any,
    seqlen: int,
) -> dict[str, Any]:
    layers = _layers(model)
    hooks: list[Any] = []
    last: dict[int, torch.Tensor] = {}

    def make_hook(i: int):
        def hook(_m: Any, _inp: Any, out: Any):
            x = out[0] if isinstance(out, (tuple, list)) else out
            # The pinned custom decoder stores ``feat`` as CPU float64 before
            # every reduction.  Convert at capture time, rather than reducing
            # on NPU/FP16 where accumulation order and rounding differ.
            last[i] = x.detach().cpu().double()

        return hook

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(make_hook(i)))
    counts = {"initial_token": 0, "strong_delimiter": 0, "weak_semantic": 0, "other": 0}
    final_seq: list[str] = []
    strong = {
        ".",
        "<0x0A>",
        ",",
        ";",
        ":",
        "!",
        "?",
        "-",
        "--",
        "---",
        "'",
        '"',
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "/",
        "\\",
        "|",
        "*",
        "&",
        "^",
        "%",
        "$",
        "#",
        "@",
        "~",
        "`",
    }
    weak = {
        "",
        "and",
        "from",
        "of",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "for",
        "with",
        "is",
        "was",
        "are",
        "were",
        "to",
        "by",
        "as",
        "that",
        "this",
        "it",
        "but",
        "or",
        "if",
        "not",
    }
    try:
        for seq in _sequences(tokenizer, data, rng, 100, seqlen, device):
            _call(model, seq)
            final_seq = [tokenizer.decode(seq[0, j].item()) for j in range(seq.shape[1])]
            x = last[1]
            flat = x.abs()
            mask = flat.max(dim=-1).values > (1000 * flat.mean())
            for pos in mask[0].nonzero(as_tuple=False).reshape(-1).tolist():
                if pos == 0:
                    counts["initial_token"] += 1
                else:
                    token = tokenizer.decode([seq[0, pos].item()]).strip()
                    if token in strong:
                        counts["strong_delimiter"] += 1
                    elif token.lower() in weak:
                        counts["weak_semantic"] += 1
                    else:
                        counts["other"] += 1
        seq = _sequences(tokenizer, data, rng, 1, seqlen, device)[0]
        _call(model, seq)
        channels = np.zeros((1, 2, len(layers)), dtype=np.int64)
        for i in range(len(layers)):
            values = last[i].abs().max(dim=1).values
            channels[0, :, i] = torch.topk(values, 2, largest=True).indices.detach().cpu().numpy()
    finally:
        for h in hooks:
            h.remove()
    return {
        "schema_version": "mi.systematic-toolkit-stage/v1",
        "stage": "layer",
        "status": "complete",
        "arrays": {"activation_channel_indices_0": channels.tolist()},
        "stats": {"counts": counts, "seq": final_seq},
    }


def _down_stage(
    model: Any,
    tokenizer: Any,
    data: _RedPajama,
    rng: np.random.RandomState,
    device: Any,
    seqlen: int,
) -> dict[str, Any]:
    layers = _layers(model)
    captured: dict[int, torch.Tensor] = {}
    hooks: list[Any] = []

    def make_hook(i: int):
        def hook(_m: Any, inp: tuple[torch.Tensor, ...]):
            # Upstream llama_custom_mlp_forward likewise stores ``feat`` as
            # detached CPU float64 before top-k/median calculations.
            captured[i] = inp[0].detach().cpu().double()

        return hook

    for i, layer in enumerate(layers):
        hooks.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(i)))
    stats: list[np.ndarray] = []
    try:
        for seq in _sequences(tokenizer, data, rng, 10, seqlen, device):
            _call(model, seq)
            row = np.zeros((4, len(layers)), dtype=np.float64)
            for i in range(len(layers)):
                a = captured[i].abs()
                top = torch.topk(a.flatten(), 3).values
                row[:3, i] = _cpu64(top)
                row[3, i] = float(torch.median(a).item())
            stats.append(row)
        fixed = "Summer is warm. Winter is cold.\n"
        tokens = tokenizer(fixed, return_tensors="pt", add_special_tokens=False).input_ids.to(
            device
        )
        _call(model, tokens)
        fixed_seq = [tokenizer.decode(tokens[0, j].item()) for j in range(tokens.shape[1])]
        fixed_channels = np.zeros((2, len(layers)), dtype=np.int64)
        for i in range(len(layers)):
            values = captured[i].abs().max(dim=1).values
            fixed_channels[:, i] = torch.topk(values, 2).indices.detach().cpu().numpy()
        # The upstream's final `stats` value is the fixed-sequence tensor for
        # each configured layer.  Keep it as a JSON structure, not a science
        # subset, so consumers can audit exact shape/dtype.
        fixed_payload = {
            str(i): {"shape": list(captured[i].shape), "dtype": str(captured[i].dtype)}
            for i in range(len(layers))
        }
    finally:
        for h in hooks:
            h.remove()
    return {
        "schema_version": "mi.systematic-toolkit-stage/v1",
        "stage": "down",
        "status": "complete",
        # ``raw_systematic_outliers`` names nested NumPy values using the
        # capture path (stats_0[0], ...), not a flattened key.
        "arrays": {f"stats_0[{i}]": s.tolist() for i, s in enumerate(stats)}
        | {"activation_channel_indices_0": fixed_channels.tolist()},
        "stats": {"seq": fixed_seq, **fixed_payload},
    }


def _weight_stage(model: Any) -> dict[str, Any]:
    layers = _layers(model)
    layer_stats = np.zeros((5, len(layers)), dtype=np.float64)
    module_stats = {name: np.zeros(len(layers), dtype=np.float64) for name in _MODULES}
    for i, layer in enumerate(layers):
        w = layer.mlp.down_proj.weight.detach().cpu().abs()
        ratios = torch.max(w, 0).values / (torch.mean(w, 0) + 1e-8)
        layer_stats[0, i] = float(ratios.max().item())
        layer_stats[1, i] = float(torch.median(ratios).item())
        layer_stats[2:5, i] = ratios.sort(descending=True).indices[:3].numpy()
        for name in _MODULES:
            parent = layer.mlp if name in {"down_proj", "up_proj", "gate_proj"} else layer.self_attn
            values = getattr(parent, name).weight.detach().cpu().abs()
            row = torch.max(values, 1).values / (torch.mean(values, 1) + 1e-8)
            col = torch.max(values, 0).values / (torch.mean(values, 0) + 1e-8)
            module_stats[name][i] = max(float(row.max().item()), float(col.max().item()))
    ref = np.mean(np.stack(list(module_stats.values())), axis=0)
    return {
        "schema_version": "mi.systematic-toolkit-stage/v1",
        "stage": "weight",
        "status": "complete",
        "arrays": {
            "layer_stats_0": layer_stats.tolist(),
            "module_stats_0": {k: v.tolist() for k, v in module_stats.items()},
            "ref_median_0": ref.tolist(),
        },
    }


def _install_attention(layers: Any, sink: dict[int, np.ndarray]):
    # Deliberately mirror the pinned repository's computation rather than
    # relying on SDPA/FlashAttention, whose reduction order differs on NPU.
    import math
    import types

    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    originals = []

    def make_forward(layer_id: int, self: Any):
        def forward(
            _self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            cache_position=None,
            position_embeddings=None,
            **kwargs,
        ):
            bsz, q_len, _ = hidden_states.size()
            num_heads = getattr(_self, "num_heads", _self.config.num_attention_heads)
            num_kv = getattr(_self, "num_key_value_heads", _self.config.num_key_value_heads)
            head_dim = getattr(_self, "head_dim", _self.config.hidden_size // num_heads)
            q = _self.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
            k = _self.k_proj(hidden_states).view(bsz, q_len, num_kv, head_dim).transpose(1, 2)
            v = _self.v_proj(hidden_states).view(bsz, q_len, num_kv, head_dim).transpose(1, 2)
            if position_embeddings is None:
                cos, sin = _self.rotary_emb(v, position_ids)
            else:
                cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if past_key_value is not None:
                k, v = past_key_value.update(
                    k,
                    v,
                    _self.layer_idx,
                    {"sin": sin, "cos": cos, "cache_position": cache_position},
                )
            k, v = (
                repeat_kv(k, _self.num_key_value_groups),
                repeat_kv(v, _self.num_key_value_groups),
            )
            logits = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(_self.head_dim)
            causal = (
                torch.tril(torch.ones((q_len, q_len), device=hidden_states.device))
                .unsqueeze(0)
                .unsqueeze(0)
            )
            causal = causal.masked_fill(causal == 0, float("-inf")).masked_fill(causal == 1, 0.0)
            logits = logits + causal.expand(bsz, 1, q_len, q_len)
            probs = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32).to(q.dtype)
            sink[layer_id] = _cpu64(probs[0])
            out = torch.matmul(probs, v).transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
            out = _self.o_proj(out)
            # Transformers 4.45 LlamaDecoderLayer unpacks exactly two values;
            # the pinned notebook does not use cache/attention outputs.
            return out, (probs if output_attentions else None)

        return types.MethodType(forward, self)

    for i, layer in enumerate(layers):
        originals.append(layer.self_attn.forward)
        layer.self_attn.forward = make_forward(i, layer.self_attn)
    return originals


def _attention_stage(
    model: Any,
    tokenizer: Any,
    data: _RedPajama,
    rng: np.random.RandomState,
    device: Any,
    seqlen: int,
) -> dict[str, Any]:
    layers = _layers(model)
    sink: dict[int, np.ndarray] = {}
    originals = _install_attention(layers, sink)
    try:
        first = _sequences(tokenizer, data, rng, 1, 1024, device)[0]
        _call(model, first)
        data_heads = np.stack([sink[i].sum(axis=1) for i in range(len(layers))])
        # The pinned notebook calls get_data again for its layer-wise plot.
        # This second draw advances the shared NumPy RNG independently; reusing
        # the first sequence shifts both data_1 and the later 100-sample stage.
        second = _sequences(tokenizer, data, rng, 1, 1024, device)[0]
        _call(model, second)
        data_layers = np.stack([sink[i].mean(axis=0).sum(axis=0) for i in range(len(layers))])
        layer3: dict[str, int] = {
            "initial_token": 0,
            "strong_delimiter": 0,
            "weak_semantic": 0,
            "other": 0,
        }
        final_seq: list[str] = []
        # The repository calls get_data(100,4096) after both 1024-token calls.
        strong = {
            ".",
            "<0x0A>",
            ",",
            ";",
            ":",
            "!",
            "?",
            "-",
            "--",
            "---",
            "'",
            '"',
            "(",
            ")",
            "[",
            "]",
            "{",
            "}",
            "/",
            "\\",
            "|",
            "*",
            "&",
            "^",
            "%",
            "$",
            "#",
            "@",
            "~",
            "`",
        }
        weak = {
            "",
            "and",
            "from",
            "of",
            "1",
            "2",
            "3",
            "4",
            "5",
            "6",
            "7",
            "8",
            "9",
            "the",
            "a",
            "an",
            "in",
            "on",
            "at",
            "for",
            "with",
            "is",
            "was",
            "are",
            "were",
            "to",
            "by",
            "as",
            "that",
            "this",
            "it",
            "but",
            "or",
            "if",
            "not",
        }
        for seq in _sequences(tokenizer, data, rng, 100, seqlen, device):
            _call(model, seq)
            final_seq = [tokenizer.decode(seq[0, j].item()) for j in range(seq.shape[1])]
            sums = sink[3].mean(axis=0).sum(axis=0)
            for p in np.flatnonzero(sums >= seqlen * 0.1).tolist():
                if p == 0:
                    layer3["initial_token"] += 1
                else:
                    tok = tokenizer.decode([seq[0, p].item()]).strip()
                    layer3[
                        "strong_delimiter"
                        if tok in strong
                        else "weak_semantic"
                        if tok.lower() in weak
                        else "other"
                    ] += 1
    finally:
        for layer, original in zip(layers, originals, strict=False):
            layer.self_attn.forward = original
    return {
        "schema_version": "mi.systematic-toolkit-stage/v1",
        "stage": "attention",
        "status": "complete",
        "arrays": {"data_0": data_heads.tolist(), "data_1": data_layers.tolist()},
        "stats": {"counts": layer3, "seq": final_seq},
    }


def run_repository_stage(
    *,
    stage: str,
    model: Any,
    tokenizer: Any,
    device: Any,
    data_path: str | Path,
    progress: Callable[[str], None] | None = None,
    seqlen: int = 4096,
) -> dict[str, Any]:
    """Run one exact repository stage without importing its source files."""
    if stage not in {"layer", "down", "weight", "attention"}:
        raise ValueError("stage must be layer, down, weight, or attention")
    np.random.seed(1)
    torch.manual_seed(1)
    data = _RedPajama(data_path)
    rng = np.random.RandomState(1)
    if progress:
        progress(f"systematic/{stage}: loaded {len(data.offsets)} records")
    if stage == "weight":
        return _weight_stage(model)
    if stage == "layer":
        return _layer_stage(model, tokenizer, data, rng, device, seqlen)
    if stage == "down":
        return _down_stage(model, tokenizer, data, rng, device, seqlen)
    return _attention_stage(model, tokenizer, data, rng, device, seqlen)
