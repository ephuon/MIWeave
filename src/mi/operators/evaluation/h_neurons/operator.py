from __future__ import annotations

import math
from contextlib import contextmanager
from importlib import import_module
from typing import Any

import numpy as np
import torch

from mi.core.artifacts import Artifact
from mi.models.handle import ModelHandle
from mi.runtime.assets import AssetResource
from mi.runtime.context import ExecutionContext
from mi.runtime.toy import DatasetResource


def _dataset(inputs: dict[str, Any]) -> DatasetResource:
    value = inputs.get("data")
    if not isinstance(value, DatasetResource):
        raise TypeError("data input is not a DatasetResource")
    return value


def _asset(inputs: dict[str, Any]) -> AssetResource:
    value = inputs.get("protocol")
    if not isinstance(value, AssetResource):
        raise TypeError("protocol input is not an AssetResource")
    return value


def _model(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelHandle:
    value = inputs.get("model", ctx.model)
    if not isinstance(value, ModelHandle):
        raise TypeError("model input is not a ModelHandle")
    return value


def _blocks(model: Any) -> list[Any]:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None:
        raise ValueError("H-Neurons requires a causal model with model.layers")
    blocks = list(layers)
    if not blocks or any(not hasattr(block.mlp, "down_proj") for block in blocks):
        raise ValueError("H-Neurons requires MLP down_proj modules")
    return blocks


@contextmanager
def _evaluation(model: torch.nn.Module):
    training = model.training
    flags = [parameter.requires_grad for parameter in model.parameters()]
    try:
        model.eval()
        yield
    finally:
        for parameter, flag in zip(model.parameters(), flags, strict=True):
            parameter.requires_grad_(flag)
            parameter.grad = None
        model.train(training)


def _cett(
    activation: torch.Tensor, weight: torch.Tensor, output: torch.Tensor, epsilon: float
) -> torch.Tensor:
    values = activation.detach().abs()
    magnitudes = weight.detach().norm(dim=0)
    denominator = output.detach().norm(dim=-1, keepdim=True) + epsilon
    result = values * magnitudes / denominator
    if not torch.isfinite(result).all():
        raise ValueError("H-Neurons CETT contains non-finite values")
    return result


def _mean_regions(
    values: torch.Tensor, answer: tuple[int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    start, end = answer
    if not 0 <= start < end <= values.shape[0]:
        raise ValueError("invalid H-Neurons answer span")
    answer_values = values[start:end]
    other_values = torch.cat((values[:start], values[end:]), dim=0)
    if not len(other_values):
        raise ValueError("H-Neurons complement region is empty")
    return answer_values.mean(dim=0), other_values.mean(dim=0)


def _classifier_rows(
    features: dict[str, dict[int, dict[str, list[float]]]],
    records: list[dict[str, Any]],
    layers: list[int],
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    by_class = {
        label: [
            record
            for record in records
            if record["split"] == "train" and record["probe_class"] == label
        ]
        for label in ("hallucinated", "faithful")
    }
    ordered = (
        [(record, "answer", 1) for record in by_class["hallucinated"]]
        + [(record, "answer", 0) for record in by_class["faithful"]]
        + [(record, "other", 0) for record in by_class["faithful"]]
        + [(record, "other", 0) for record in by_class["hallucinated"]]
    )
    if not all(by_class.values()):
        raise ValueError("H-Neurons training requires both classes")
    identities = [
        {"record_id": record["id"], "region": region, "label": label}
        for record, region, label in ordered
    ]
    x = np.asarray(
        [
            [value for layer in layers for value in features[record["id"]][layer][region]]
            for record, region, _label in ordered
        ],
        dtype=np.float64,
    )
    y = np.asarray([label for _record, _region, label in ordered], dtype=np.int64)
    return x, y, identities


def measure_identification(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, protocol, handle = _dataset(inputs), _asset(inputs), _model(ctx, inputs)
    runtime = ctx.runtime_for_model(handle)
    manifest = protocol.payload
    if (
        not isinstance(manifest, dict)
        or manifest.get("schema_version") != "h-neurons-genuine-reduced-protocol/v1"
    ):
        raise ValueError("unsupported H-Neurons protocol")
    if manifest.get("model") != {
        "source": params["model_source"],
        "revision": params["model_revision"],
    }:
        raise ValueError("H-Neurons protocol model identity mismatch")
    if handle.identity.revision != params["model_revision"]:
        raise ValueError("H-Neurons model revision mismatch")
    records = list(data.records)
    if len(records) != params["expected_record_count"] or len(
        {row["id"] for row in records}
    ) != len(records):
        raise ValueError("H-Neurons record count or identity mismatch")
    layers = [int(layer) for layer in params["layers"]]
    if manifest.get("layers") != layers:
        raise ValueError("H-Neurons layer protocol mismatch")
    blocks = _blocks(runtime.model)
    if any(layer < 0 or layer >= len(blocks) for layer in layers):
        raise ValueError("H-Neurons layer outside model")

    features: dict[str, dict[int, dict[str, list[float]]]] = {}
    rows: list[dict[str, Any]] = []
    with _evaluation(runtime.model), torch.inference_mode():
        for record in records:
            ids = record.get("input_ids")
            span = record.get("answer_span")
            if (
                not isinstance(ids, list)
                or not ids
                or not all(isinstance(value, int) for value in ids)
            ):
                raise ValueError("H-Neurons requires prepared input_ids")
            if not isinstance(span, list) or len(span) != 2:
                raise ValueError("H-Neurons requires prepared answer_span")
            activations: list[torch.Tensor] = []
            output_norms: list[torch.Tensor] = []
            weight_norms = torch.stack(
                [block.mlp.down_proj.weight.detach().norm(dim=0) for block in blocks]
            ).to(runtime.device)
            handles = []

            def save(
                _module: Any,
                args: tuple[Any, ...],
                output: torch.Tensor,
                *,
                activations: list[torch.Tensor] = activations,
                output_norms: list[torch.Tensor] = output_norms,
            ) -> None:
                if (
                    not args
                    or not isinstance(args[0], torch.Tensor)
                    or not isinstance(output, torch.Tensor)
                ):
                    raise ValueError("H-Neurons down_proj tensors unavailable")
                activations.append(args[0].detach())
                output_norms.append(output.detach().norm(dim=-1, keepdim=True))

            try:
                for block in blocks:
                    handles.append(block.mlp.down_proj.register_forward_hook(save))
                tensor = torch.tensor([ids], dtype=torch.long, device=runtime.device)
                runtime.model(tensor)
            finally:
                for hook in handles:
                    hook.remove()
            if len(activations) != len(blocks) or len(output_norms) != len(blocks):
                raise ValueError("H-Neurons did not capture every model layer")
            activation_tensor = torch.stack([value[0] for value in activations]).transpose(0, 1)
            norm_tensor = torch.stack([value[0] for value in output_norms]).transpose(0, 1)
            values = (
                activation_tensor.abs()
                * weight_norms.unsqueeze(0)
                / (norm_tensor + float(params["epsilon"]))
            ).transpose(0, 1)[layers]
            if not torch.isfinite(values).all():
                raise ValueError("H-Neurons CETT contains non-finite values")
            start, end = int(span[0]), int(span[1])
            if not 0 <= start < end <= values.shape[1] or end - start == values.shape[1]:
                raise ValueError("invalid H-Neurons answer span or empty complement")
            answer_values = values[:, start:end].mean(dim=1).float().cpu()
            other_values = (
                torch.cat((values[:, :start], values[:, end:]), dim=1).mean(dim=1).float().cpu()
            )
            record_features: dict[int, dict[str, list[float]]] = {}
            for offset, layer in enumerate(layers):
                answer, other = answer_values[offset], other_values[offset]
                record_features[layer] = {"answer": answer.tolist(), "other": other.tolist()}
                rows.append(
                    {
                        "record_id": record["id"],
                        "question_id": record["question_id"],
                        "split": record["split"],
                        "probe_class": record["probe_class"],
                        "layer": layer,
                        "input_ids": ids,
                        "answer_span": span,
                        "answer": answer.tolist(),
                        "other": other.tolist(),
                    }
                )
            features[record["id"]] = record_features

    try:
        LogisticRegression = import_module("sklearn.linear_model").LogisticRegression
    except ImportError as error:
        raise RuntimeError("H-Neurons identification requires scikit-learn") from error
    x, y, training_rows = _classifier_rows(features, records, layers)
    estimator = LogisticRegression(
        penalty="l1",
        C=float(params["regularization_c"]),
        solver="liblinear",
        max_iter=int(params["max_iterations"]),
        random_state=int(params["random_state"]),
    ).fit(x, y)
    coefficient = estimator.coef_[0]
    selected = np.flatnonzero(coefficient > 0)
    width = rows[0]["answer"].__len__()
    selection = [
        {"flat_index": int(index), "layer": layers[int(index) // width], "unit": int(index) % width}
        for index in selected
    ]
    held_out = [record for record in records if record["split"] == "test"]
    predictions = []
    for record in held_out:
        vector = np.asarray(
            [[value for layer in layers for value in features[record["id"]][layer]["answer"]]],
            dtype=np.float64,
        )
        probability = float(estimator.predict_proba(vector)[0, 1])
        if not math.isfinite(probability):
            raise ValueError("H-Neurons probability is non-finite")
        predictions.append(
            {
                "record_id": record["id"],
                "target": int(record["probe_class"] == "hallucinated"),
                "probability": probability,
                "label": int(probability >= 0.5),
            }
        )
    payload = {
        "schema_version": "h-neurons-genuine-reduced/v1",
        "model_source": params["model_source"],
        "model_revision": params["model_revision"],
        "device": str(runtime.device),
        "layers": layers,
        "features": rows,
        "training_rows": training_rows,
        "coefficients": coefficient.tolist(),
        "intercept": estimator.intercept_.tolist(),
        "selection": selection,
        "predictions": predictions,
        "cleanup": {"hook_count": 0, "training_restored": runtime.model.training},
    }
    return {
        "report": Artifact(
            "HNeuronIdentificationReport",
            payload,
            producer_step=step_id,
            producer_operator="h_neurons.measure_identification",
            model_fingerprint=handle.fingerprint,
            tokenizer_fingerprint=ctx.tokenizer.fingerprint,
            data_fingerprints=[data.fingerprint],
            asset_fingerprints=[protocol.fingerprint],
        )
    }
