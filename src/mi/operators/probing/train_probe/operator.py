from __future__ import annotations

import random
from collections import defaultdict
from importlib import import_module
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.inputs import _dataset, _unwrap
from mi.runtime.context import ExecutionContext
from mi.runtime.toy import dataset_fingerprint


def train_probe(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    source = _unwrap(inputs["activations"])
    rows = list(source["rows"])
    effective_params = dict(params)
    if effective_params.get("batch_size") is None:
        effective_params["batch_size"] = ctx.default_batch_size
    group_by = params.get("group_by")
    label_field = str(params.get("label_field", "label"))
    data_input = inputs.get("data")
    data_labels: dict[str, Any] | None = None
    data_splits: dict[str, Any] | None = None
    if data_input is not None:
        data = _dataset({"data": data_input})
        data_labels = {}
        split_field = params.get("split_field")
        data_splits = {} if split_field is not None else None
        for record in ctx.track(data.records, label="probe_labels", unit="records"):
            if label_field not in record:
                raise ValueError(f"probe data is missing label field {label_field!r}")
            data_labels[str(record["id"])] = record[label_field]
            if split_field is not None:
                if split_field in record:
                    split_value = record[split_field]
                elif split_field in record.get("_groups", {}):
                    split_value = record["_groups"][split_field]
                else:
                    raise ValueError(f"probe data is missing split field {split_field!r}")
                assert data_splits is not None
                data_splits[str(record["id"])] = split_value
    tasks: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        task = row.get("group_values", row.get("groups", {})).get(group_by) if group_by else None
        tasks[task].append(row)
    controls = params.get("controls")
    use_zero = (
        bool(params["zero_input_control"])
        if params.get("zero_input_control") is not None
        else controls is not None and "zero_input" in controls
    )
    probe_items: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for task, task_rows in tasks.items():
        record_labels = {}
        for row in task_rows:
            record_id = str(row["record_id"])
            if data_labels is not None:
                if record_id not in data_labels:
                    raise ValueError("activation record is missing from probe data")
                record_labels[record_id] = data_labels[record_id]
            elif label_field == "label":
                record_labels[record_id] = row["label"]
            else:
                raise ValueError("non-default label_field requires the optional probe data input")
        if data_splits is None:
            train_ids, test_ids = _split_records(
                record_labels,
                train_fraction=float(params.get("train_fraction", 0.8)),
                seed=ctx.seed_for(step_id, str(task)),
            )
        else:
            assert data_splits is not None
            if params.get("train_values") is None:
                task_splits = {record_id: data_splits[record_id] for record_id in record_labels}
                train_ids, test_ids = _fixed_split_records(record_labels, task_splits)
            else:
                train_values = set(params["train_values"])
                validation_values = set(params["validation_values"])
                test_values = set(params["test_values"])
                train_ids = {
                    record_id
                    for record_id in record_labels
                    if data_splits.get(record_id) in train_values
                }
                test_ids = {
                    record_id
                    for record_id in record_labels
                    if data_splits.get(record_id) in validation_values | test_values
                }
                if not train_ids or not test_ids:
                    raise ValueError(
                        "explicit probe split produced an empty train or evaluation set"
                    )
        coordinates: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in task_rows:
            coordinates[
                (row["component"], row["layer"], row.get("token_slot", row["token"]))
            ].append(row)
        for coordinate, coordinate_rows in coordinates.items():
            by_id = {str(row["record_id"]): row for row in coordinate_rows}
            if set(by_id) != set(record_labels):
                raise ValueError("each probe coordinate must cover every task record exactly once")
            token_semantics = {
                (row.get("token_id"), row.get("token_text")) for row in coordinate_rows
            }
            if len(token_semantics) != 1:
                raise ValueError(
                    "probe task contains inconsistent token semantics at one token_slot"
                )
            annotation_semantics = {
                stable_digest(row.get("annotations", {})) for row in coordinate_rows
            }
            if len(annotation_semantics) != 1:
                raise ValueError(
                    "probe task contains inconsistent token annotations at one token_slot"
                )
            labels = sorted(set(record_labels.values()), key=repr)
            label_index = {label: index for index, label in enumerate(labels)}
            ordered_train = sorted(train_ids)
            features = torch.tensor(
                [
                    by_id[record_id].get("values", by_id[record_id]["vector"])
                    for record_id in ordered_train
                ],
                dtype=torch.float32,
            )
            targets = torch.tensor(
                [label_index[record_labels[record_id]] for record_id in ordered_train],
                dtype=torch.long,
            )
            variants = [("conditional", False)]
            if use_zero:
                variants.append(("zero_input", True))
            for variant_index, (variant, zero_input) in enumerate(variants):
                seed = ctx.seed_for(
                    step_id,
                    f"{task}:{coordinate}",
                    variant_index,
                )
                if params.get("solver", "torch_adam") == "torch_adam":
                    probe_device = (
                        ctx.model_runtime.device
                        if ctx.model_runtime is not None
                        else torch.device("cpu")
                    )
                    probe = _fit_linear_probe(
                        features,
                        targets,
                        classes=len(labels),
                        params=effective_params,
                        seed=seed,
                        zero_input=zero_input,
                        device=probe_device,
                    )
                else:
                    probe = _fit_sklearn_probe(
                        features,
                        targets,
                        classes=len(labels),
                        params=effective_params,
                        seed=seed,
                        zero_input=zero_input,
                    )
                probe_items.append(
                    {
                        "task_group_value": task,
                        "task_group_values": {group_by: task} if group_by else {},
                        "component": coordinate[0],
                        "layer": coordinate[1],
                        "token_slot": coordinate[2],
                        "variant": variant,
                        "classes": labels,
                        "feature_size": features.shape[1],
                        "weights": probe.weight.detach().cpu().tolist(),
                        "bias": probe.bias.detach().cpu().tolist(),
                    }
                )
                for record_id in sorted(test_ids):
                    row = by_id[record_id]
                    feature = (
                        torch.tensor(row.get("values", row["vector"]), dtype=torch.float32)
                        .unsqueeze(0)
                        .to(probe.weight.device)
                    )
                    if zero_input:
                        feature.zero_()
                    with torch.inference_mode():
                        logits = probe(feature)[0]
                        probabilities = torch.softmax(logits, dim=-1)
                        log_probabilities = torch.log_softmax(logits, dim=-1)
                    target = label_index[record_labels[record_id]]
                    prediction_rows.append(
                        {
                            "task_group_value": task,
                            "record_id": row["record_id"],
                            "group_values": row.get("group_values", row.get("groups", {})),
                            "groups": row.get("group_values", row.get("groups", {})),
                            "annotations": row.get("annotations", {}),
                            "component": coordinate[0],
                            "layer": coordinate[1],
                            "token_slot": coordinate[2],
                            "token": row.get("token_index", row.get("token")),
                            "token_id": row.get("token_id"),
                            "token_text": row.get("token_text"),
                            "variant": variant,
                            "true_label": record_labels[record_id],
                            "predicted_label": labels[int(probabilities.argmax())],
                            "classes": labels,
                            "probabilities": {
                                str(label): float(probabilities[index])
                                for index, label in enumerate(labels)
                            },
                            "target": target,
                            "true_label_log_probability": float(log_probabilities[target]),
                        }
                    )
    common = {
        "activation_fingerprint": source.get("activation_fingerprint"),
        "task_group_dimension": group_by,
        "task_group_dimensions": [group_by] if group_by else [],
        "group_dimensions": source.get("group_dimensions", []),
        "annotation_dimensions": source.get("annotation_dimensions", []),
        "split_field": params.get("split_field"),
    }
    prediction_domain = {}
    if data_input is not None:
        predicted_ids = {str(row["record_id"]) for row in prediction_rows}
        prediction_records = [
            record for record in data.records if str(record["id"]) in predicted_ids
        ]
        prediction_domain = {
            "prediction_data_fingerprint": dataset_fingerprint(prediction_records),
            "prediction_record_ids": [record["id"] for record in prediction_records],
            "prediction_record_fingerprints": {
                str(record["id"]): stable_digest(record) for record in prediction_records
            },
        }
    outputs = {
        "predictions": _artifact(
            "ProbePredictions",
            {**common, **prediction_domain, "rows": prediction_rows},
            step_id,
            "train_probe",
        )
    }
    outputs["probes"] = _artifact(
        "ProbeSet",
        {**common, "items": probe_items},
        step_id,
        "train_probe",
    )
    return outputs


def _split_records(
    record_labels: dict[str, Any],
    *,
    train_fraction: float,
    seed: int,
) -> tuple[set[str], set[str]]:
    by_label: dict[Any, list[str]] = defaultdict(list)
    for record_id, label in record_labels.items():
        by_label[label].append(record_id)
    if len(by_label) < 2:
        raise ValueError("probe task requires at least two labels")
    train: set[str] = set()
    test: set[str] = set()
    for label, record_ids in sorted(by_label.items(), key=lambda item: repr(item[0])):
        if len(record_ids) < 2:
            raise ValueError(f"probe label {label!r} requires at least two records")
        ordered = sorted(record_ids)
        random.Random(stable_digest([seed, repr(label)])).shuffle(ordered)
        test_count = max(
            1,
            min(len(ordered) - 1, round(len(ordered) * (1 - train_fraction))),
        )
        test.update(ordered[:test_count])
        train.update(ordered[test_count:])
    return train, test


def _fixed_split_records(
    record_labels: dict[str, Any], record_splits: dict[str, str]
) -> tuple[set[str], set[str]]:
    if set(record_splits) != set(record_labels):
        raise ValueError("probe split field must cover every task record exactly once")
    unknown = sorted(set(record_splits.values()) - {"train", "test"})
    if unknown:
        raise ValueError(f"probe split field contains unsupported values: {unknown}")
    train = {record_id for record_id, split in record_splits.items() if split == "train"}
    test = {record_id for record_id, split in record_splits.items() if split == "test"}
    labels = set(record_labels.values())
    for label in labels:
        if not any(record_labels[record_id] == label for record_id in train):
            raise ValueError(f"probe training split has no records for label {label!r}")
        if not any(record_labels[record_id] == label for record_id in test):
            raise ValueError(f"probe test split has no records for label {label!r}")
    return train, test


def _fit_linear_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    classes: int,
    params: dict[str, Any],
    seed: int,
    zero_input: bool,
    device: torch.device,
) -> torch.nn.Linear:
    loss_input = str(params.get("loss_input", "logits"))
    if loss_input == "probabilities":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            npu = getattr(torch, "npu", None)
            if device.type == "npu" and npu is not None and npu.is_available():
                npu.manual_seed_all(seed)
            probe = torch.nn.Linear(features.shape[1], classes).to(device)
            optimizer = torch.optim.Adam(
                probe.parameters(),
                lr=float(params.get("learning_rate", 0.0001)),
                weight_decay=float(params.get("weight_decay", 0.0)),
            )
            loss_function = torch.nn.CrossEntropyLoss()
            train_features = features.to(device)
            if zero_input:
                train_features = torch.zeros_like(train_features)
            train_targets = F.one_hot(targets.to(device).long(), num_classes=classes).float()
            train_dataset = torch.utils.data.TensorDataset(train_features, train_targets)
            train_dataloader = torch.utils.data.DataLoader(
                dataset=train_dataset,
                batch_size=int(params.get("batch_size") or len(features)),
                shuffle=True,
            )
            for _ in range(int(params.get("epochs", 15))):
                for batch_features, batch_targets in train_dataloader:
                    optimizer.zero_grad()
                    probabilities = F.softmax(probe(batch_features), dim=-1)
                    loss = loss_function(probabilities, batch_targets)
                    if not torch.isfinite(loss):
                        raise ValueError("probe training produced non-finite loss")
                    loss.backward()
                    optimizer.step()
        if any(not torch.isfinite(parameter).all() for parameter in probe.parameters()):
            raise ValueError("probe training produced non-finite parameters")
        return probe

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        probe = torch.nn.Linear(features.shape[1], classes, dtype=torch.float32)
    optimizer = torch.optim.Adam(
        probe.parameters(),
        lr=float(params.get("learning_rate", 0.0001)),
        weight_decay=float(params.get("weight_decay", 0.0)),
    )
    batch_size = int(params.get("batch_size") or len(features))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    train_features = torch.zeros_like(features) if zero_input else features
    for _ in range(int(params.get("epochs", 15))):
        order = torch.randperm(len(features), generator=generator)
        for start in range(0, len(features), batch_size):
            index = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = probe(train_features[index])
            loss = F.cross_entropy(logits, targets[index])
            if not torch.isfinite(loss):
                raise ValueError("probe training produced non-finite loss")
            loss.backward()
            optimizer.step()
    if any(not torch.isfinite(parameter).all() for parameter in probe.parameters()):
        raise ValueError("probe training produced non-finite parameters")
    return probe


def _fit_sklearn_probe(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    classes: int,
    params: dict[str, Any],
    seed: int,
    zero_input: bool,
) -> torch.nn.Linear:
    try:
        logistic_regression = import_module("sklearn.linear_model").LogisticRegression
    except ImportError as error:
        raise RuntimeError("liblinear/lbfgs probe training requires scikit-learn") from error
    values = torch.zeros_like(features) if zero_input else features
    solver = str(params["solver"])
    estimator = logistic_regression(
        C=float(params.get("regularization_c", 1.0)),
        solver=solver,
        max_iter=int(params.get("max_iterations", 1000)),
        random_state=seed,
    )
    estimator.fit(values.numpy(), targets.numpy())
    probe = torch.nn.Linear(features.shape[1], classes, dtype=torch.float32)
    coefficient = torch.tensor(estimator.coef_, dtype=torch.float32)
    intercept = torch.tensor(estimator.intercept_, dtype=torch.float32)
    with torch.no_grad():
        if classes == 2 and coefficient.shape[0] == 1:
            probe.weight.zero_()
            probe.bias.zero_()
            probe.weight[1].copy_(coefficient[0])
            probe.bias[1].copy_(intercept[0])
        else:
            if coefficient.shape != probe.weight.shape:
                raise ValueError("sklearn probe coefficient shape is incompatible")
            probe.weight.copy_(coefficient)
            probe.bias.copy_(intercept)
    return probe
