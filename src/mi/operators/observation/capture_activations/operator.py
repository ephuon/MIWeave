from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.core.tensor_sidecars import (
    save_tensor_sidecar,
)
from mi.data.token_layout import PositionSelector
from mi.operators.shared.artifacts import _artifact
from mi.operators.shared.capture import _capture_many, _coordinate, _layout_tensors, _record_layout
from mi.operators.shared.inputs import _dataset
from mi.operators.shared.runtime import _eval_mode, _runtime
from mi.runtime.context import ExecutionContext


def _selector(params: dict[str, Any]) -> tuple[PositionSelector, str | int]:
    config = params.get("tokens") or params.get("token_selector") or {"mode": "last"}
    if isinstance(config, str):
        config = {"position": config}
    mode = config.get("mode")
    position = config.get("position")
    if mode == "span":
        selector = PositionSelector("span", span=str(config["field"]))
        return selector, "last" if position == "last" else 0
    if mode == "all_valid" or position == "all":
        return PositionSelector("all"), 0
    return PositionSelector("last"), "last"


def capture_activations(
    ctx: ExecutionContext,
    inputs: dict[str, Any],
    params: dict[str, Any],
    step_id: str,
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    components = list(params["components"])
    layers = (
        list(range(runtime.num_layers))
        if params.get("layers", "all") == "all"
        else [int(value) for value in params["layers"]]
    )
    coordinates = [
        _coordinate(component, None if component == "embedding.output" else layer)
        for component in components
        for layer in ([None] if component == "embedding.output" else layers)
    ]
    selector, fixed_slot = _selector(params)
    annotation_fields = list(params.get("token_annotations", []))
    rows: list[dict[str, Any]] = []
    with _eval_mode(runtime), torch.inference_mode():
        for record in ctx.track(data.records, label="capture", unit="records"):
            layout = _record_layout(data, record, member=params.get("input_member"))
            positions = selector.select(layout)
            if selector.kind == "span" and fixed_slot == "last":
                positions = positions[-1:]
            ids, mask = _layout_tensors(runtime, layout)
            captured = _capture_many(runtime, ids, mask, coordinates)
            for coordinate in coordinates:
                tensor = captured[coordinate]
                if tensor.ndim != 3 or not torch.isfinite(tensor).all():
                    raise ValueError(f"invalid activation at {coordinate}")
                for slot_index, token_index in enumerate(positions):
                    annotations: dict[str, Any] = {}
                    for field in annotation_fields:
                        values = record.get(field)
                        if not isinstance(values, list) or len(values) != len(positions):
                            raise ValueError(
                                f"token annotation {field} must align with selected tokens"
                            )
                        annotations[field] = values[slot_index]
                    values = tensor[0, token_index].detach().float().cpu().tolist()
                    token_slot: str | int = "last" if fixed_slot == "last" else slot_index
                    groups = dict(record.get("_groups", {}))
                    rows.append(
                        {
                            "record_id": record["id"],
                            "component": coordinate.component.value,
                            "layer": coordinate.layer,
                            "token": token_index,
                            "token_index": token_index,
                            "token_slot": token_slot,
                            "token_id": layout.input_ids[token_index],
                            "token_text": layout.tokens[token_index],
                            "vector": values,
                            "values": values,
                            "label": params.get("label_value", record.get("label")),
                            "groups": groups,
                            "group_values": groups,
                            "annotations": annotations,
                        }
                    )
    selector_identity = {
        "components": components,
        "layers": layers,
        "selector": params.get("tokens") or params.get("token_selector") or {"mode": "last"},
        "annotations": annotation_fields,
    }
    selector_fingerprint = stable_digest(selector_identity)
    payload = {
        "model_fingerprint": runtime.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
        "tokenizer_fingerprint": ctx.tokenizer.fingerprint,
        "selector_fingerprint": selector_fingerprint,
        "activation_fingerprint": stable_digest(
            {
                "model": runtime.handle.fingerprint,
                "data": data.fingerprint,
                "tokenizer": ctx.tokenizer.fingerprint,
                "selector": selector_fingerprint,
            }
        ),
        "group_dimensions": list(data.config.groups),
        "annotation_dimensions": annotation_fields,
        "rows": rows,
    }
    outputs = {
        "activations": _artifact(
            "ActivationSet",
            payload,
            step_id,
            "capture_activations",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
    if bool(params.get("emit_diagnostics", False)):
        matrix = torch.tensor([row["vector"] for row in rows], dtype=torch.float32)
        index_rows = [
            {key: value for key, value in row.items() if key not in {"vector", "values"}}
            for row in rows
        ]
        outputs["diagnostics"] = _artifact(
            "ActivationDiagnostics",
            {
                "row_index": index_rows,
                "activations": save_tensor_sidecar(ctx, matrix, dtype="float32"),
            },
            step_id,
            "capture_activations",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    return outputs
