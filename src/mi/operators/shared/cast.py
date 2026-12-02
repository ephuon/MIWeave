"""Independent, opt-in CAST numerics; no IBM runtime imports (ADR-0043)."""

from __future__ import annotations

import dis
import sys
from contextlib import ExitStack, contextmanager
from importlib import import_module
from types import FrameType
from typing import Any

import numpy as np
import torch

from mi.core.tensor_sidecars import save_tensor_sidecar
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as common
from mi.runtime.context import ExecutionContext
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.toy import DatasetResource


def _array(value: Any) -> dict[str, Any]:
    array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
    if not np.isfinite(array).all():
        raise ValueError("ibm_cast requires finite intermediate tensors")
    return {"dtype": str(array.dtype), "shape": list(array.shape), "values": array.tolist()}


def validate_runtime(ctx: ExecutionContext, runtime: ModelRuntime) -> None:
    if (
        runtime.handle.identity.backend != "transformers"
        or runtime.model.config.model_type != "llama"
    ):
        raise ValueError("ibm_cast currently requires a Transformers Llama model")
    if getattr(runtime.tokenizer.tokenizer, "model_input_names", None) != [
        "input_ids",
        "attention_mask",
    ]:
        raise ValueError("ibm_cast requires a tokenizer with only input_ids and attention_mask")
    if ctx.default_batch_size != 1:
        raise ValueError("ibm_cast requires default_batch_size=1")
    if (
        ctx.parallel_partial
        or (ctx.parallel is not None and ctx.parallel.world_size > 1)
        or getattr(runtime.model, "hf_device_map", None)
    ):
        raise ValueError("ibm_cast requires unsharded, single-process execution")
    if runtime.dtype not in {torch.float16, torch.float32}:
        raise ValueError("ibm_cast supports only float16 or float32 model execution")
    devices = {p.device for p in runtime.model.parameters()}
    if (
        len(devices) != 1
        or any(p.dtype != runtime.dtype for p in runtime.model.parameters())
        or any(
            d.type != runtime.device.type
            or (
                runtime.device.type != "cpu"
                and runtime.device.index is not None
                and d.index != runtime.device.index
            )
            for d in devices
        )
    ):
        raise ValueError("ibm_cast model parameters must match the runtime device and dtype")


def pairwise_pca(hiddens: np.ndarray, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        PCA = import_module("sklearn.decomposition").PCA
    except ImportError as error:
        raise RuntimeError("ibm_cast PCA fitting requires scikit-learn") from error

    if (
        hiddens.ndim != 2
        or hiddens.shape[0] < 2
        or hiddens.shape[0] % 2
        or hiddens.shape[1] == 0
        or hiddens.dtype not in (np.float16, np.float32)
    ):
        raise ValueError("ibm_cast PCA requires interleaved floating-point paired rows")
    if not np.isfinite(hiddens).all():
        raise ValueError("ibm_cast PCA requires finite activations")
    if not 0 <= seed < 2**32:
        raise ValueError("ibm_cast requires a 32-bit NumPy seed")
    # Preserve model-dtype addition/subtraction, including float16 rounding.
    centers = (hiddens[0::2] + hiddens[1::2]) / 2
    training = hiddens.copy()
    training[0::2] -= centers
    training[1::2] -= centers
    if not np.isfinite(training).all() or not np.any(training):
        raise ValueError("paired PCA differences are zero or non-finite")
    pca = PCA(n_components=1, whiten=False, random_state=np.random.RandomState(seed)).fit(training)
    components = pca.components_
    if components is None:
        raise ValueError("ibm_cast PCA did not produce a component")
    direction = components.astype(np.float32).squeeze(axis=0)
    projections = (hiddens @ direction) / np.linalg.norm(direction)
    smaller = np.mean(projections[0::2] < projections[1::2])
    larger = np.mean(projections[0::2] > projections[1::2])
    if smaller > larger:
        direction *= -1
    evidence = {
        "hiddens": _array(hiddens),
        "pair_centers": _array(centers),
        "pca_input": _array(training),
        "pca_mean": _array(pca.mean_),
        "components_before_polarity": _array(pca.components_),
        "singular_values": _array(pca.singular_values_),
        "explained_variance_ratio": _array(pca.explained_variance_ratio_),
        "projections_before_polarity": _array(projections),
        "positive_smaller_mean": smaller.item(),
        "positive_larger_mean": larger.item(),
        "solver": pca._fit_svd_solver,
        "numeric_mode": "ibm_cast",
        "pca_seed": seed,
    }
    return direction, evidence


def fit_direction(
    ctx: ExecutionContext, runtime: ModelRuntime, data: DatasetResource, params: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    validate_runtime(ctx, runtime)
    layer = params["layer"]
    if params["component"] != "layer.output" or layer < 0 or layer >= runtime.num_layers - 1:
        raise ValueError("ibm_cast fitting requires a non-final layer.output coordinate")
    selector = params["tokens"]
    if isinstance(selector, dict) and selector.keys() == {"mode"}:
        selector = selector["mode"]
    if not isinstance(selector, str) or selector not in {
        "last",
        "last_valid",
        "all_valid",
        "mean_valid",
    }:
        raise ValueError("unsupported ibm_cast activation token selector")
    policy = data.config.tokenization
    if (
        policy.special_tokens != "tokenizer_default"
        or policy.padding != "none"
        or policy.overflow.mode != "error"
    ):
        raise ValueError(
            "ibm_cast fitting requires default special tokens, no padding, and error overflow"
        )
    ids = [str(record["id"]) for record in data.records]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("paired PCA requires non-empty, unique record IDs")
    members = (params["positive_member"], params["negative_member"])
    if members[0] == members[1]:
        raise ValueError("paired PCA requires two distinct members")
    rows, forwards, raw = [], [], []
    with common._eval_mode(runtime), torch.inference_mode():
        for record in data.records:
            for role, member in zip(("positive", "negative"), members, strict=True):
                text = record.get(member)
                if not isinstance(text, str):
                    raise ValueError("ibm_cast paired members must be present text")
                layout = shared_capture._record_layout(data, record, member=member)
                if (
                    not layout.input_ids
                    or not all(layout.attention_mask)
                    or list(layout.input_ids)
                    != runtime.tokenizer.encode(text, add_special_tokens=True)
                ):
                    raise ValueError(
                        "ibm_cast fitting layout differs from unpadded default tokenization"
                    )
                input_ids, mask = shared_capture._layout_tensors(runtime, layout)
                # Native HF call, intentionally omitting cache/return-dict overrides.
                output = runtime.model(
                    input_ids=input_ids, attention_mask=mask, output_hidden_states=True
                )
                hidden = output.hidden_states[layer + 1][0]
                if hidden.ndim != 2 or hidden.dtype != runtime.dtype:
                    raise ValueError("ibm_cast hidden state has an unexpected shape or dtype")
                raw.append(_array(hidden))
                selected = hidden[-1:, :] if selector in {"last", "last_valid"} else hidden
                rows.append(torch.mean(selected, dim=0).squeeze().cpu().numpy())
                forwards.append(
                    {
                        "record_id": str(record["id"]),
                        "role": role,
                        "input_ids": input_ids.cpu().tolist(),
                        "attention_mask": mask.cpu().tolist(),
                    }
                )
                del output
    direction, evidence = pairwise_pca(np.vstack(rows), ctx.seed)
    evidence["forwards"] = forwards
    evidence["raw_activations"] = raw
    return direction, evidence


def prepare_steering(
    condition: np.ndarray,
    behavior: np.ndarray,
    strength: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if condition.dtype != np.float32 or behavior.dtype != np.float32:
        raise ValueError("ibm_cast requires float32 source directions")
    # Scale the FP32 NumPy direction before CPU model-dtype rounding and transfer.
    control = torch.tensor(strength * behavior, dtype=dtype).to(device)
    direction = torch.tensor(condition, dtype=dtype).to(device)
    projector = torch.ger(direction, direction) / torch.dot(direction, direction)
    if not all(bool(torch.isfinite(v).all()) for v in (control, direction, projector)):
        raise ValueError("ibm_cast steering tensors must be finite after dtype conversion")
    return direction, projector, control


def condition_score(
    hidden: torch.Tensor, projector: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    reduced = hidden.mean(dim=0)
    projected = torch.tanh(torch.matmul(projector, reduced))
    score = torch.dot(reduced.flatten(), projected.flatten()) / (
        torch.norm(reduced) * torch.norm(projected)
    )
    if not bool(torch.isfinite(score)):
        raise ValueError("ibm_cast condition score is non-finite")
    return reduced, projected, score


def _tensor(ctx: ExecutionContext, value: torch.Tensor) -> dict[str, Any]:
    if not bool(torch.isfinite(value).all()):
        raise ValueError("ibm_cast generation requires finite intermediate tensors")
    return save_tensor_sidecar(ctx, value)


def _cache_metadata(cache: Any) -> Any:
    if cache is None:
        return None
    if type(cache).__name__ != "DynamicCache" or not hasattr(cache, "layers"):
        raise ValueError("ibm_cast generation currently requires a DynamicCache")
    layers = []
    for layer in cache.layers:
        tensors = {}
        for name in ("keys", "values"):
            value = getattr(layer, name, None)
            tensors[name] = (
                {"dtype": str(value.dtype), "shape": list(value.shape)}
                if isinstance(value, torch.Tensor)
                else None
            )
        layers.append(tensors)
    return {
        "type": type(cache).__name__,
        "sequence_length": int(cache.get_seq_length()),
        "layers": layers,
    }


@contextmanager
def _steering_scope(
    ctx: ExecutionContext,
    runtime: ModelRuntime,
    params: dict[str, Any],
    condition: np.ndarray,
    behavior: np.ndarray,
    record_id: str,
    decisions: list[dict[str, Any]],
    evidence: dict[str, Any],
):
    previous_profile = sys.getprofile()
    if previous_profile is not None:
        raise RuntimeError("ibm_cast score observation requires an unoccupied Python profiler")
    processor_code = import_module(
        "transformers.generation.logits_process"
    ).LogitsProcessorList.__call__.__code__
    direction, projector, control = prepare_steering(
        condition, behavior, params["strength"], dtype=runtime.dtype, device=runtime.device
    )
    evidence.update(
        {
            "record_id": record_id,
            "condition_direction": _tensor(ctx, direction),
            "condition_projector": _tensor(ctx, projector),
            "control": _tensor(ctx, control),
            "forwards": [],
            "conditions": [],
            "behaviors": [],
        }
    )
    state: dict[str, Any] = {
        "score": None,
        "active": False,
        "forward_index": -1,
        "condition_calls": 0,
        "behavior_calls": 0,
        "processor_calls": 0,
    }

    def observe_scores(frame: FrameType, event: str, result: Any) -> None:
        if frame.f_code is not processor_code or event != "return":
            return
        # A failed processor also produces a profiler return event, but is not
        # a successful Tensor return. Preserve its original exception.
        if dis.opname[frame.f_code.co_code[frame.f_lasti]] not in {"RETURN_VALUE", "RETURN_CONST"}:
            return
        row = evidence["forwards"][-1]
        if "processed_scores" in row or state["processor_calls"] != state["forward_index"]:
            raise ValueError("ibm_cast logits-processor order differs from native model calls")
        row["processed_scores"] = _tensor(ctx, result)
        state["processor_calls"] += 1

    def hidden_input(args: Any, kwargs: dict[str, Any]) -> torch.Tensor:
        value = args[0] if args else kwargs.get("hidden_states")
        if (
            not isinstance(value, torch.Tensor)
            or value.ndim != 3
            or value.shape[0] != 1
            or value.shape[-1] != direction.numel()
            or value.dtype != runtime.dtype
        ):
            raise ValueError("ibm_cast layer input violates single-record/dimension/dtype contract")
        return value

    def observe_condition(_module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        hidden = hidden_input(args, kwargs)
        state["condition_calls"] += 1
        row = {"forward_index": state["forward_index"], "hidden": _tensor(ctx, hidden)}
        if state["condition_calls"] == 1:
            reduced, projected, score = condition_score(hidden[0], projector)
            number = float(score.item())
            state["score"] = number
            state["active"] = (
                number > params["threshold"]
                if params["comparator"] == "greater_than"
                else number < params["threshold"]
            )
            row.update(
                {
                    "reduced": _tensor(ctx, reduced),
                    "projected": _tensor(ctx, projected),
                    "score_tensor": _tensor(ctx, score),
                }
            )
        row.update({"score": state["score"], "active": state["active"]})
        evidence["conditions"].append(row)

    def apply_behavior(_module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        hidden = hidden_input(args, kwargs)
        state["behavior_calls"] += 1
        row = {
            "forward_index": state["forward_index"],
            "before": _tensor(ctx, hidden),
            "active": state["active"],
        }
        if state["active"]:
            hidden[0] = hidden[0] + control.to(dtype=hidden.dtype)
        row["after"] = _tensor(ctx, hidden)
        evidence["behaviors"].append(row)

    def before(_model: Any, args: Any, kwargs: dict[str, Any]) -> None:
        if args:
            raise ValueError("ibm_cast native generation requires keyword model inputs")
        ids, mask = kwargs.get("input_ids"), kwargs.get("attention_mask")
        if (
            not isinstance(ids, torch.Tensor)
            or not isinstance(mask, torch.Tensor)
            or ids.ndim != 2
            or ids.shape[0] != 1
            or not bool(mask.all())
        ):
            raise ValueError("ibm_cast native forward violates single-record/no-padding contract")
        if state["processor_calls"] != state["forward_index"] + 1:
            raise ValueError("ibm_cast previous forward lacks its processed scores")
        state["forward_index"] += 1
        values = {}
        for key, value in kwargs.items():
            if key == "past_key_values":
                values[key] = _cache_metadata(value)
            elif isinstance(value, torch.Tensor):
                values[key] = _tensor(ctx, value)
            elif value is None or isinstance(value, (str, bool, int, float)):
                values[key] = value
            else:
                raise ValueError(f"unsupported ibm_cast native forward argument: {key}")
        evidence["forwards"].append({"forward_index": state["forward_index"], "kwargs": values})

    def after(_model: Any, _args: Any, output: Any) -> None:
        if (
            state["condition_calls"] != state["forward_index"] + 1
            or state["behavior_calls"] != state["condition_calls"]
        ):
            raise ValueError("ibm_cast condition/behavior forward counts differ")
        evidence["forwards"][-1].update(
            {
                "logits": _tensor(ctx, output.logits),
                "output_cache": _cache_metadata(output.past_key_values),
            }
        )
        decisions.append(
            {
                "record_id": record_id,
                "return_index": 0,
                "forward_index": state["forward_index"],
                "raw_score": state["score"],
                "score": state["score"],
                "threshold": params["threshold"],
                "active": state["active"],
            }
        )

    with ExitStack() as stack:
        stack.callback(runtime.model.register_forward_pre_hook(before, with_kwargs=True).remove)
        stack.callback(runtime.model.register_forward_hook(after).remove)
        blocks = runtime.model.model.layers
        stack.callback(
            blocks[params["condition_layer"]]
            .register_forward_pre_hook(observe_condition, with_kwargs=True)
            .remove
        )
        stack.callback(
            blocks[params["behavior_layer"]]
            .register_forward_pre_hook(apply_behavior, with_kwargs=True)
            .remove
        )
        stack.callback(sys.setprofile, previous_profile)
        sys.setprofile(observe_scores)
        yield state


def generate(
    ctx: ExecutionContext,
    runtime: ModelRuntime,
    data: DatasetResource,
    params: dict[str, Any],
    condition_payload: dict[str, Any],
    behavior_payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    validate_runtime(ctx, runtime)
    if (
        params["condition_component"] != "layer.input"
        or params["behavior_component"] != "layer.input"
        or params["comparator"] not in {"greater_than", "less_than"}
    ):
        raise ValueError(
            "ibm_cast requires block-input steering and strict greater/less comparators"
        )
    if (
        data.config.tokenization.special_tokens != "none"
        or data.config.tokenization.padding != "none"
        or data.config.tokenization.overflow.mode != "error"
    ):
        raise ValueError(
            "ibm_cast generation requires no special tokens/padding and error overflow"
        )
    if ctx.tokenizer.eos_token_id is None:
        raise ValueError("ibm_cast generation requires tokenizer eos_token_id")
    vectors = []
    for payload in (condition_payload, behavior_payload):
        vector = np.asarray(payload["values"], dtype=np.float32)
        if (
            vector.ndim != 1
            or vector.size != runtime.model.config.hidden_size
            or not np.isfinite(vector).all()
            or not np.any(vector)
        ):
            raise ValueError(
                "ibm_cast generation requires finite nonzero matching direction dimensions"
            )
        if payload.get("provenance", {}).get("numeric_mode") != "ibm_cast":
            raise ValueError("ibm_cast generation requires explicit ibm_cast direction provenance")
        vectors.append(vector)
    rows: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    with common._eval_mode(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="CAST generation", unit="records"):
            layout = shared_capture._record_layout(data, record)
            ids = list(layout.input_ids)
            if (
                not ids
                or not all(layout.attention_mask)
                or ids != ctx.tokenizer.encode(record["input"], add_special_tokens=False)
            ):
                raise ValueError(
                    "ibm_cast generation layout differs from unpadded plain tokenization"
                )
            input_ids, mask = shared_capture._layout_tensors(runtime, layout)
            evidence: dict[str, Any] = {}
            with _steering_scope(
                ctx, runtime, params, vectors[0], vectors[1], str(record["id"]), decisions, evidence
            ) as state:
                output = runtime.model.generate(
                    input_ids=input_ids,
                    attention_mask=mask,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    max_new_tokens=params["max_new_tokens"],
                    eos_token_id=ctx.tokenizer.eos_token_id,
                    pad_token_id=ctx.tokenizer.eos_token_id,
                    use_cache=True,
                )
            if (
                not isinstance(output, torch.Tensor)
                or output.ndim != 2
                or output.shape[0] != 1
                or output[0, : len(ids)].tolist() != ids
            ):
                raise ValueError("ibm_cast native generation did not preserve one prompt prefix")
            generated = output[0, len(ids) :].tolist()
            if (
                not generated
                or len(generated) > params["max_new_tokens"]
                or len(generated) != state["forward_index"] + 1
                or len(generated) != state["processor_calls"]
            ):
                raise ValueError("ibm_cast generation length and forward count disagree")
            finish = "eos" if generated[-1] == ctx.tokenizer.eos_token_id else "length"
            if finish == "length" and len(generated) != params["max_new_tokens"]:
                raise ValueError("ibm_cast native generation stopped for an undeclared reason")
            text = ctx.tokenizer.decode(generated, skip_special_tokens=True)
            groups = dict(record.get("_groups", {}))
            rows.append(
                {
                    "record_id": record["id"],
                    "return_index": 0,
                    "group_values": groups,
                    "groups": groups,
                    "generated_token_ids": generated,
                    "generated_ids": generated,
                    "generated_text": text,
                    "continuation": text,
                    "finish_reason": finish,
                    "input": record["input"],
                }
            )
            traces.append(evidence)
    return {"rows": rows}, {
        "rows": decisions,
        "dynamic_latch": True,
        "repository_generation": {"numeric_mode": "ibm_cast", "records": traces},
    }
