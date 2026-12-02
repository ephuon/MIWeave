from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.operators.shared.legacy_toy import _artifact, _dataset, _model
from mi.runtime.context import ExecutionContext


def acdc_discover_circuit(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, handle = _dataset(inputs), _model(ctx, inputs)
    clean_member = params.get("clean_member", "clean")
    corrupted_member = params.get("corrupted_member", "corrupted")
    threshold = float(params["threshold"])
    patch_source = params.get("patch_source", "corrupted")
    prepared: list[dict[str, Any]] = []
    with torch.no_grad():
        for record in data.records:
            pair = record["input"]
            clean_ids = ctx.tokenizer.encode(pair[clean_member])
            corrupted_ids = ctx.tokenizer.encode(pair[corrupted_member])
            if len(clean_ids) != len(corrupted_ids):
                raise ValueError("ACDC clean/corrupted token sequences must align")
            clean_logits, _ = handle.model(torch.tensor([clean_ids]), capture=True)
            _, corrupted = handle.model(torch.tensor([corrupted_ids]), capture=True)
            prepared.append(
                {
                    "clean_ids": clean_ids,
                    "clean_logits": clean_logits[0, -1].detach(),
                    "corrupted": corrupted,
                }
            )
    toy_model: Any = handle.model
    block_count = len(toy_model.blocks)
    candidates = [
        {
            "name": "embedding.output->layer.0.input",
            "component": "layer.input",
            "layer": 0,
            "source": ("embedding.output", None),
        },
        *[
            {
                "name": f"layer.{layer - 1}.output->layer.{layer}.input",
                "component": "layer.input",
                "layer": layer,
                "source": ("layer.output", layer - 1),
            }
            for layer in range(1, block_count)
        ],
        {
            "name": f"layer.{block_count - 1}.output->logits",
            "component": "layer.output",
            "layer": block_count - 1,
            "source": ("layer.output", block_count - 1),
        },
    ]
    ordered = list(reversed(candidates))

    def objective(record: dict[str, Any], removed: list[dict[str, Any]]) -> float:
        plans = []
        for edge in removed:
            source = record["corrupted"][edge["source"]]
            if patch_source == "zero":
                source = torch.zeros_like(source)
            plans.append(
                {
                    "mode": "replace",
                    "component": edge["component"],
                    "layer": edge["layer"],
                    "direction": source[0].tolist(),
                }
            )
        logits, _ = handle.model(torch.tensor([record["clean_ids"]]), interventions=plans)
        clean_probability = torch.softmax(record["clean_logits"], dim=-1)
        return float(
            F.kl_div(
                torch.log_softmax(logits[0, -1], dim=-1),
                clean_probability,
                reduction="sum",
            ).detach()
        )

    decisions = []
    removed: list[dict[str, Any]] = []
    kept: list[str] = []
    for edge in ordered:
        effects = []
        for record in prepared:
            current = objective(record, removed)
            tested = objective(record, [*removed, edge])
            effects.append(tested - current)
        effect = float(np.mean(effects))
        keep = effect >= threshold
        decisions.append(
            {
                "edge": edge["name"],
                "effect": effect,
                "decision": "keep" if keep else "prune",
            }
        )
        if keep:
            kept.append(str(edge["name"]))
        else:
            removed.append(edge)
    candidate_names = [edge["name"] for edge in ordered]
    identity = {
        "candidate_edges": candidate_names,
        "kept_edges": kept,
        "threshold": threshold,
        "objective": "kl_divergence",
        "patch_source": patch_source,
    }
    return {
        "circuit": _artifact(
            "CircuitGraph",
            {**identity, "fingerprint": stable_digest(identity)},
            step_id,
            "acdc.discover_circuit",
            model=handle,
            data=data,
        ),
        "decisions": _artifact(
            "EdgeDecisionTable",
            {"rows": decisions},
            step_id,
            "acdc.discover_circuit",
            model=handle,
            data=data,
        ),
    }
