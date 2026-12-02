from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext
from mi.runtime.toy import DatasetResource


def _single_record_data(data: DatasetResource, record: dict[str, Any]) -> DatasetResource:
    return DatasetResource(
        data.name,
        [record],
        data.fingerprint,
        data.config,
        {record["id"]: data.layouts[record["id"]]},
    )


def measure_checkpoint_series(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    manifest = _payload(inputs["checkpoints"])
    checkpoints = manifest.get("checkpoints") if isinstance(manifest, dict) else None
    if not isinstance(checkpoints, list) or not checkpoints:
        raise ValueError("CheckpointSeriesManifest must contain ordered checkpoints")
    steps = [int(item["step"]) for item in checkpoints]
    if steps != sorted(steps) or len(steps) != len(set(steps)):
        raise ValueError("checkpoint steps must be strictly increasing")
    if params["operation"] != "modular_addition":
        raise ValueError("grokking progress v1 supports modular_addition only")
    modulus = int(params["modulus"])
    basis_payload = _payload(inputs["fourier_basis"])
    basis_values = (
        basis_payload.get("matrix", basis_payload.get("values"))
        if isinstance(basis_payload, dict)
        else basis_payload
    )
    basis = torch.as_tensor(basis_values, dtype=torch.float64)
    if basis.shape != (modulus, modulus) or not torch.isfinite(basis).all():
        raise ValueError("Fourier basis must be a finite [modulus, modulus] matrix")
    gram = basis.T @ basis
    if not torch.allclose(gram, torch.eye(modulus, dtype=gram.dtype), atol=1e-6, rtol=1e-6):
        raise ValueError("Fourier basis must be orthonormal")
    frequencies = [int(value) for value in params["key_frequencies"]]
    if frequencies != sorted(set(frequencies)) or any(
        value < 1 or value > (modulus - 1) // 2 for value in frequencies
    ):
        raise ValueError("key_frequencies must be sorted unique valid Fourier frequencies")
    split_values = {
        params["train_value"],
        params["test_value"],
    }
    for record in data.records:
        split = record.get("_groups", {}).get(
            params["split_group"], record.get(params["split_group"])
        )
        if split not in split_values:
            raise ValueError("checkpoint data contains an undeclared split value")
        if any(field not in record for field in params["input_fields"]):
            raise ValueError("checkpoint data is missing an input field")
        if params["target_field"] not in record:
            raise ValueError("checkpoint data is missing target_field")

    verified: list[tuple[dict[str, Any], Path, str]] = []
    for item in checkpoints:
        source = item.get("path", item.get("source"))
        if not source:
            raise ValueError("checkpoint entry requires path/source")
        path = Path(str(source))
        if not path.is_absolute():
            path = (ctx.config_path.parent / path).resolve()
        if not path.is_file():
            raise ValueError(f"checkpoint file does not exist: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        expected = str(item.get("checksum", ""))
        if expected.startswith("sha256:"):
            expected = expected.split(":", 1)[1]
        if not expected or digest != expected:
            raise ValueError("checkpoint checksum mismatch")
        verified.append((item, path, digest))

    model = runtime.model
    original_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    original_gradients = {
        name: None if value.grad is None else value.grad.detach().clone()
        for name, value in model.named_parameters()
    }
    original_training = model.training
    rows: list[dict[str, Any]] = []

    def restore() -> None:
        model.load_state_dict(original_state, strict=True)
        for name, parameter in model.named_parameters():
            gradient = original_gradients[name]
            parameter.grad = None if gradient is None else gradient.to(parameter)
        model.train(original_training)

    state: object
    try:
        for item, path, digest in verified:
            restore()
            if path.suffix.lower() == ".npz":
                with np.load(path, allow_pickle=False) as archive:
                    state = {name: torch.as_tensor(archive[name]).clone() for name in archive.files}
            else:
                loaded = torch.load(path, map_location="cpu", weights_only=True)
                state = (
                    loaded.get("state_dict", loaded.get("model_state_dict", loaded))
                    if isinstance(loaded, dict)
                    else loaded
                )
            if not isinstance(state, dict):
                raise ValueError("checkpoint does not contain a state dict")
            model.load_state_dict(state, strict=True)
            model.eval()
            split_logits: dict[Any, list[torch.Tensor]] = defaultdict(list)
            split_targets: dict[Any, list[int]] = defaultdict(list)
            with torch.no_grad():
                for record in data.records:
                    operands = [int(record[field]) for field in params["input_fields"]]
                    if any(value < 0 or value >= modulus for value in operands):
                        raise ValueError("modular operand is out of range")
                    target = int(record[params["target_field"]])
                    if target < 0 or target >= modulus:
                        raise ValueError("modular target is out of range")
                    ids = torch.tensor([operands], dtype=torch.long, device=runtime.device)
                    logits = (
                        runtime.forward(ids)
                        .logits[0, -1, :modulus]
                        .detach()
                        .float()
                        .cpu()
                        .to(torch.float64)
                    )
                    if not torch.isfinite(logits).all():
                        raise ValueError("checkpoint forward produced non-finite logits")
                    split = record.get("_groups", {}).get(
                        params["split_group"], record.get(params["split_group"])
                    )
                    split_logits[split].append(logits)
                    split_targets[split].append(target)
            selected_columns = [0]
            for frequency in frequencies:
                selected_columns.extend([2 * frequency - 1, 2 * frequency])
            projector = basis[:, selected_columns] @ basis[:, selected_columns].T
            for split in (params["train_value"], params["test_value"]):
                if not split_logits[split]:
                    raise ValueError("each declared split must contain records")
                logits = torch.stack(split_logits[split])
                targets = torch.tensor(split_targets[split], dtype=torch.long)
                variants = {
                    "": logits,
                    "restricted_": logits @ projector,
                    "trig_": logits @ projector,
                    "excluded_": logits - logits @ projector,
                }
                for measure in params["measures"]:
                    value: float | None = None
                    for prefix, candidate in variants.items():
                        if measure == f"{prefix}loss":
                            value = float(F.cross_entropy(candidate, targets))
                        elif measure == f"{prefix}accuracy":
                            value = float((candidate.argmax(-1) == targets).double().mean())
                    if measure == "weight_l2":
                        value = math.sqrt(
                            sum(
                                float(parameter.detach().cpu().double().square().sum())
                                for parameter in model.parameters()
                            )
                        )
                    elif measure == "logit_frequency_coefficient":
                        coefficients = logits @ basis
                        value = float(coefficients[:, selected_columns].abs().mean())
                    elif measure == "fourier_embedding_norm":
                        embedding_module = (
                            model.get_input_embeddings()
                            if hasattr(model, "get_input_embeddings")
                            else None
                        )
                        embedding_weight = getattr(embedding_module, "weight", None)
                        if embedding_weight is None:
                            embedding_weight = getattr(model, "W_E", None)
                        if embedding_weight is None:
                            embedding_weight = getattr(
                                getattr(model, "embedding", None), "weight", None
                            )
                        if not isinstance(embedding_weight, torch.Tensor):
                            raise ValueError("model does not expose its token embedding weight")
                        if embedding_weight.ndim != 2 or embedding_weight.shape[0] < modulus:
                            raise ValueError("token embedding weight is incompatible with modulus")
                        embedding = embedding_weight[:modulus].detach().cpu().double()
                        coefficients = basis.T @ embedding
                        value = float(coefficients[selected_columns].square().sum().sqrt())
                    elif measure == "fourier_neuron_energy":
                        coefficients = logits @ basis
                        value = float(coefficients[:, selected_columns].square().mean())
                    if value is None:
                        raise ValueError(f"unsupported grokking progress measure: {measure}")
                    if not math.isfinite(value):
                        raise ValueError("checkpoint progress measure is non-finite")
                    rows.append(
                        {
                            "checkpoint_step": int(item["step"]),
                            "checkpoint_checksum": f"sha256:{digest}",
                            "measure": measure,
                            "split": split,
                            "value": value,
                        }
                    )
            restore()
    finally:
        restore()
    return {
        "measures": _artifact(
            "ProgressMeasureTable",
            {"rows": rows, "operation": params["operation"], "modulus": params["modulus"]},
            step_id,
            "grokking.measure_checkpoint_series",
            data=data,
        )
    }
