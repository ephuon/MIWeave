from __future__ import annotations

from typing import Any

import torch

from mi.core.artifacts import Artifact
from mi.operators.shared import capture as common
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.capture import _capture_vectors, _layers
from mi.operators.shared.inputs import _data
from mi.runtime.context import ExecutionContext


def project_vocabulary(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), common._runtime(ctx, inputs)
    layers = _layers(runtime, params["layers"])
    captures = _capture_vectors(
        ctx, inputs, data, "layer.output", layers, selector=params.get("tokens", "last")
    )
    output_rows = []
    top_k = int(params["top_k"])
    for row in captures:
        hidden = row["vectors"][-1].to(device=runtime.device, dtype=runtime.dtype)
        with torch.no_grad():
            logits = runtime.intermediate_logits(hidden).detach().float().cpu()
        probabilities = torch.softmax(logits, dim=-1)
        k = min(top_k, probabilities.numel())
        order = sorted(
            range(probabilities.numel()), key=lambda index: (-float(probabilities[index]), index)
        )[:k]
        candidate_masses = {}
        record = row["record"]
        for label, reference in params.get("candidate_token_fields", {}).items():
            field = reference.get("field", reference) if isinstance(reference, dict) else reference
            candidates = record.get(field)
            if not isinstance(candidates, list):
                raise ValueError(f"candidate token field {field!r} must be a list")
            token_ids = []
            for candidate in candidates:
                if isinstance(candidate, int):
                    token_ids.append(candidate)
                else:
                    encoded = ctx.tokenizer.encode(str(candidate), add_special_tokens=False)
                    if len(encoded) != 1:
                        raise ValueError("candidate strings must encode to one token")
                    token_ids.append(encoded[0])
            if len(token_ids) != len(set(token_ids)):
                raise ValueError("candidate token set contains duplicates")
            candidate_masses[label] = float(probabilities[token_ids].sum())
        entropy = float(-(probabilities * torch.log2(probabilities.clamp_min(1e-30))).sum())
        output_rows.append(
            {
                "record_id": row["record_id"],
                "layer": row["layer"],
                "top_tokens": [
                    {
                        "token_id": index,
                        "token_text": ctx.tokenizer.decode([index]),
                        "logit": float(logits[index]),
                        "probability": float(probabilities[index]),
                        "rank": rank + 1,
                    }
                    for rank, index in enumerate(order)
                ],
                "entropy_bits": entropy,
                "candidate_masses": candidate_masses,
                "groups": row["groups"],
            }
        )
    return {
        "projections": _artifact(
            "VocabularyProjectionTable",
            {"rows": output_rows, "component": "layer.output"},
            step_id,
            "project_vocabulary",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        )
    }
