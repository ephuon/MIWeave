from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.data.token_layout import PositionSelector
from mi.models.handle import ModelHandle, clone_model
from mi.runtime.context import ExecutionContext
from mi.runtime.toy import DatasetResource, ToyLM


def _model(ctx: ExecutionContext, inputs: dict[str, Any]) -> ModelHandle:
    value = inputs.get("model", ctx.model)
    if isinstance(value, Artifact):
        value = value.payload
    if not isinstance(value, ModelHandle):
        raise TypeError("model input is not a ModelHandle")
    return value


def _dataset(inputs: dict[str, Any]) -> DatasetResource:
    value = inputs["data"]
    if not isinstance(value, DatasetResource):
        raise TypeError("data input is not a DatasetResource")
    return value


def _artifact(
    artifact_type: str,
    payload: Any,
    step_id: str,
    operator: str,
    *,
    model: ModelHandle | None = None,
    data: DatasetResource | None = None,
    cacheable: bool = True,
) -> Artifact:
    return Artifact(
        artifact_type,
        payload,
        producer_step=step_id,
        producer_operator=operator,
        model_fingerprint=model.fingerprint if model else None,
        data_fingerprints=[data.fingerprint] if data else [],
        cacheable=cacheable,
    )


OperatorFunction = Callable[
    [ExecutionContext, dict[str, Any], dict[str, Any], str], dict[str, Artifact]
]


def _encode(ctx: ExecutionContext, text: str) -> torch.Tensor:
    return torch.tensor([ctx.tokenizer.encode(text)], dtype=torch.long)


def _plans(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    value = inputs.get("planlist")
    if value is None:
        return []
    if isinstance(value, Artifact):
        return list(value.payload)
    return list(value)


def capture_activations(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _dataset(inputs), _model(ctx, inputs)
    components = params.get("components", ["layer.output"])
    layers = params.get("layers", "all")
    selector_config = params.get("token_selector", {"position": "last"})
    if isinstance(selector_config, str):
        selector_config = {"position": selector_config}
    position = selector_config.get("position", "last")
    selector = PositionSelector("last" if position == "last" else "all")
    rows: list[dict[str, Any]] = []
    model = handle.model
    model.eval()
    with torch.no_grad():
        for record in data.records:
            input_value = record["input"]
            if isinstance(input_value, dict):
                member = params.get("input_member")
                if not member or member not in input_value:
                    raise ValueError("paired capture requires a valid input_member")
                input_value = input_value[member]
            layout = ctx.tokenizer.layout(
                str(input_value),
                subject=record.get("subject"),
                question=record.get("question"),
            )
            positions = selector.select(layout)
            _, activations = model(torch.tensor([layout.input_ids], dtype=torch.long), capture=True)
            for (component, layer), tensor in activations.items():
                if component not in components:
                    continue
                if layers != "all" and layer not in layers:
                    continue
                for token in positions:
                    rows.append(
                        {
                            "record_id": record["id"],
                            "component": component,
                            "layer": layer,
                            "token": token,
                            "vector": tensor[0, token].detach().cpu().tolist(),
                            "label": record.get("label"),
                            "groups": record.get("_groups", {}),
                            "annotations": record.get("annotations", {}),
                        }
                    )
    return {
        "activations": _artifact(
            "ActivationSet", {"rows": rows}, step_id, "capture_activations", model=handle, data=data
        )
    }


def train_probe(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    source: Artifact = inputs["activations"]
    rows = source.payload["rows"]
    labels = sorted({str(row["label"]) for row in rows})
    if len(labels) < 2:
        raise ValueError("probe training requires at least two labels")
    label_index = {label: index for index, label in enumerate(labels)}
    features = torch.tensor([row["vector"] for row in rows], dtype=torch.float32)
    targets = torch.tensor([label_index[str(row["label"])] for row in rows])
    classes = len(labels)
    one_hot = F.one_hot(targets, classes).float()
    ridge = 1e-4 * torch.eye(features.shape[1])
    weights = torch.linalg.solve(features.T @ features + ridge, features.T @ one_hot)
    logits = features @ weights
    probabilities = torch.softmax(logits, dim=-1)
    priors = torch.bincount(targets, minlength=classes).float()
    priors /= priors.sum()
    payload_rows = []
    for row, target, probability in zip(rows, targets, probabilities, strict=True):
        payload_rows.append(
            {
                "record_id": row["record_id"],
                "target": int(target),
                "probabilities": probability.tolist(),
                "zero_probabilities": priors.tolist(),
                "component": row["component"],
                "layer": row["layer"],
                "token": row["token"],
                "groups": row["groups"],
                "annotations": row["annotations"],
            }
        )
    return {
        "predictions": _artifact(
            "ProbePredictions",
            {"labels": labels, "rows": payload_rows},
            step_id,
            "train_probe",
        )
    }


def compute_v_information(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    rows = inputs["predictions"].payload["rows"]
    epsilon = float(params.get("epsilon", 0.01))
    probe_loss = 0.0
    zero_loss = 0.0
    for row in rows:
        target = row["target"]
        probe_loss -= math.log(float(row["probabilities"][target]) + epsilon)
        zero_loss -= math.log(float(row["zero_probabilities"][target]) + epsilon)
    count = max(len(rows), 1)
    metrics = {
        "probe_cross_entropy": probe_loss / count,
        "zero_cross_entropy": zero_loss / count,
        "v_information": (zero_loss - probe_loss) / count,
        "count": len(rows),
    }
    return {"metrics": _artifact("MetricTable", metrics, step_id, "compute_v_information")}


def build_direction(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _dataset(inputs), _model(ctx, inputs)
    if len(data.records) != 1 or not isinstance(data.records[0]["input"], dict):
        raise ValueError("build_direction requires exactly one paired record")
    record = data.records[0]
    positive = params["positive_member"]
    negative = params["negative_member"]
    pair = record["input"]
    layer = int(params["layer"])
    component = params.get("component", "layer.input")
    tensors = []
    with torch.no_grad():
        for member in (positive, negative):
            ids = _encode(ctx, pair[member])
            _, activations = handle.model(ids, capture=True)
            tensors.append(activations[(component, layer)][0])
    max_length = max(value.shape[0] for value in tensors)
    padded = []
    for value in tensors:
        if value.shape[0] < max_length:
            value = torch.cat(
                [value, torch.zeros(max_length - value.shape[0], value.shape[1])], dim=0
            )
        padded.append(value)
    payload = {
        "direction": (padded[0] - padded[1]).tolist(),
        "component": component,
        "layer": layer,
        "alignment": params.get("alignment", "right_pad"),
        "model_fingerprint": handle.fingerprint,
        "tokenizer_fingerprint": ctx.tokenizer.fingerprint,
    }
    return {
        "direction": _artifact(
            "ActivationDirection", payload, step_id, "build_direction", model=handle, data=data
        )
    }


def define_intervention(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    direction_artifact: Artifact | None = inputs.get("direction")
    if direction_artifact:
        payload = direction_artifact.payload
        if payload["model_fingerprint"] != ctx.model.fingerprint:
            raise ValueError("direction model fingerprint does not match environment model")
        if payload["tokenizer_fingerprint"] != ctx.tokenizer.fingerprint:
            raise ValueError("direction tokenizer fingerprint does not match")
        plan = {
            "mode": params.get("mode", "add"),
            "strength": float(params.get("strength", 1.0)),
            "component": payload["component"],
            "layer": payload["layer"],
            "direction": payload["direction"],
            "position": params.get("position", "front"),
            "scope": params.get("scope", "prompt_only"),
        }
    else:
        plan = dict(params)
    return {"planlist": _artifact("InterventionPlanList", [plan], step_id, "define_intervention")}


def generate_text(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle, plans = _dataset(inputs), _model(ctx, inputs), _plans(inputs)
    max_new = int(params.get("max_new_tokens", 4))
    rows = []
    handle.model.eval()
    with torch.no_grad():
        for record in data.records:
            ids = ctx.tokenizer.encode(str(record["input"]))
            generated: list[int] = []
            for _ in range(max_new):
                tensor = torch.tensor([ids + generated], dtype=torch.long)
                logits, _ = handle.model(tensor, interventions=plans)
                token = int(logits[0, -1].argmax())
                generated.append(token)
            rows.append(
                {
                    "record_id": record["id"],
                    "input": record["input"],
                    "generated_ids": generated,
                    "continuation": ctx.tokenizer.decode(generated),
                    "groups": record.get("_groups", {}),
                }
            )
    return {
        "generations": _artifact(
            "GenerationTable", {"rows": rows}, step_id, "generate_text", model=handle, data=data
        )
    }


def _sequence_nll(
    ctx: ExecutionContext,
    model: ToyLM,
    text: str,
    plans: list[dict[str, Any]],
) -> tuple[float, list[float]]:
    ids = ctx.tokenizer.encode(text)
    if len(ids) < 2:
        ids = ids + ids
    tensor = torch.tensor([ids], dtype=torch.long)
    logits, _ = model(tensor, interventions=plans)
    losses = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        tensor[:, 1:].reshape(-1),
        reduction="none",
    )
    return float(losses.mean().detach()), losses.detach().cpu().tolist()


def score_model(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle, plans = _dataset(inputs), _model(ctx, inputs), _plans(inputs)
    rows, token_rows = [], []
    for record in data.records:
        text = str(record.get("text", record["input"]))
        nll, token_losses = _sequence_nll(ctx, cast(ToyLM, handle.model), text, plans)
        rows.append({"record_id": record["id"], "mean_nll": nll, "perplexity": math.exp(nll)})
        token_rows.append({"record_id": record["id"], "nll": token_losses})
    outputs = {
        "scores": _artifact(
            "ScoreTable", {"rows": rows}, step_id, "score_model", model=handle, data=data
        )
    }
    if params.get("return_token_scores"):
        outputs["token_scores"] = _artifact(
            "TokenScoreTable",
            {"rows": token_rows},
            step_id,
            "score_model",
            model=handle,
            data=data,
        )
    return outputs


def evaluate_generations(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    generations = inputs["generations"].payload["rows"]
    data = _dataset(inputs)
    by_id = {str(record["id"]): record for record in data.records}
    correct = 0
    for row in generations:
        record = by_id[str(row["record_id"])]
        references = record.get("reference", [])
        if isinstance(references, str):
            references = [references]
        value = row["continuation"]
        if params.get("strip", True):
            value = value.strip()
            references = [item.strip() for item in references]
        if not params.get("case_sensitive", False):
            value = value.lower()
            references = [item.lower() for item in references]
        if params.get("match", "exact") == "contains_any":
            correct += int(any(reference in value for reference in references if reference))
        else:
            correct += int(value in references)
    metrics = {"accuracy": correct / max(len(generations), 1), "count": len(generations)}
    return {"metrics": _artifact("MetricTable", metrics, step_id, "evaluate_generations")}


def compute_activation_second_moment(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _dataset(inputs), _model(ctx, inputs)
    layer = int(params["layer"])
    component = params.get("component", "mlp.post_activation")
    vectors = []
    with torch.no_grad():
        for record in data.records[: params.get("sample_size")]:
            _, activations = handle.model(_encode(ctx, str(record["input"])), capture=True)
            vectors.append(
                activations[(component, layer)].reshape(
                    -1, activations[(component, layer)].shape[-1]
                )
            )
    matrix = torch.cat(vectors)
    moment = matrix.T.float() @ matrix.float() / matrix.shape[0]
    payload = {
        "matrix": moment.tolist(),
        "layer": layer,
        "component": component,
        "model_fingerprint": handle.fingerprint,
    }
    return {
        "moment": _artifact(
            "ActivationSecondMoment",
            payload,
            step_id,
            "compute_activation_second_moment",
            model=handle,
            data=data,
        )
    }


def rome_compute_update(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _dataset(inputs), _model(ctx, inputs)
    moment: Artifact = inputs["moment"]
    if moment.payload["model_fingerprint"] != handle.fingerprint:
        raise ValueError("moment model fingerprint does not match")
    if len(data.records) != 1:
        raise ValueError("ROME update requires exactly one record")
    record = data.records[0]
    layer = int(params["layer"])
    parameter_name = f"blocks.{layer}.fc_out.weight"
    parameter = dict(handle.model.named_parameters())[parameter_name]
    ids = _encode(ctx, str(record["input"]))
    target_ids = ctx.tokenizer.encode(str(record["target"]))
    logits, _ = handle.model(ids)
    objective = F.log_softmax(logits[0, -1], dim=-1)[target_ids[0]]
    gradient = torch.autograd.grad(objective, parameter)[0]
    learning_rate = float(params.get("optimization", {}).get("learning_rate", 0.5))
    if "learning_rate" in params:
        learning_rate = float(params["learning_rate"])
    left, singular, right = torch.linalg.svd(gradient.detach(), full_matrices=False)
    delta = learning_rate * singular[0] * torch.outer(left[:, 0], right[0])
    payload = {
        "base_model_fingerprint": handle.fingerprint,
        "updates": [{"parameter": parameter_name, "delta": delta.tolist(), "rank": 1}],
        "fingerprint": stable_digest(
            {"model": handle.fingerprint, "parameter": parameter_name, "delta": delta.tolist()}
        ),
    }
    return {
        "updates": _artifact(
            "WeightUpdateSet", payload, step_id, "rome.compute_update", model=handle, data=data
        )
    }


def evaluate_generation_quality(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    rows = inputs["generations"].payload["rows"]
    orders = params.get("ngram_orders", [2, 3])
    entropies: dict[int, float] = {}
    for order in orders:
        counts: dict[tuple[str, ...], int] = {}
        for row in rows:
            tokens = row["continuation"].split()
            for index in range(max(len(tokens) - int(order) + 1, 0)):
                key = tuple(tokens[index : index + int(order)])
                counts[key] = counts.get(key, 0) + 1
        total = sum(counts.values())
        entropy = 0.0
        for count in counts.values():
            probability = count / max(total, 1)
            entropy -= probability * math.log(probability + 1e-12)
        entropies[int(order)] = entropy
    return {
        "metrics": _artifact(
            "MetricTable",
            {"ngram_entropy": entropies, "count": len(rows)},
            step_id,
            "evaluate_generation_quality",
        )
    }


def apply_weight_updates(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    handle = _model(ctx, inputs)
    update_artifact: Artifact = inputs["updates"]
    payload = update_artifact.payload
    if payload["base_model_fingerprint"] != handle.fingerprint:
        raise ValueError("weight update base model fingerprint does not match")
    clone = clone_model(handle)
    parameters = dict(clone.named_parameters())
    with torch.no_grad():
        for item in payload["updates"]:
            parameter = parameters[item["parameter"]]
            parameter.add_(torch.tensor(item["delta"], dtype=parameter.dtype))
    edited = handle.clone_with_model(clone, payload["fingerprint"])
    return {
        "model": _artifact(
            "ModelHandle",
            edited,
            step_id,
            "apply_weight_updates",
            model=edited,
            cacheable=False,
        )
    }


def score_continuations(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _dataset(inputs), _model(ctx, inputs)
    rows = []
    for record in data.records:
        candidates = record.get("candidates")
        if candidates is None:
            candidates = [record.get("target", "")]
        scores = []
        for candidate in candidates:
            nll, _ = _sequence_nll(
                ctx,
                cast(ToyLM, handle.model),
                str(record["input"]) + str(candidate),
                [],
            )
            scores.append(
                {"candidate": candidate, "mean_nll": nll, "geometric_probability": math.exp(-nll)}
            )
        preferred = record.get("preferred_index", 0)
        winner = min(range(len(scores)), key=lambda index: scores[index]["mean_nll"])
        rows.append(
            {
                "record_id": record["id"],
                "scores": scores,
                "preferred_index": preferred,
                "success": winner == preferred,
                "groups": record.get("_groups", {}),
            }
        )
    return {
        "evaluation": _artifact(
            "ContinuationEvaluation",
            {"rows": rows},
            step_id,
            "score_continuations",
            model=handle,
            data=data,
        )
    }


def _not_implemented(name: str) -> OperatorFunction:
    def execute(
        ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
    ) -> dict[str, Artifact]:
        raise NotImplementedError(
            f"operator schema is registered but implementation is pending: {name}"
        )

    return execute
