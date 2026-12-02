from __future__ import annotations

from collections import defaultdict
from typing import Any

from mi.core.artifacts import Artifact, stable_digest
from mi.models.coordinates import (
    ModelComponent,
)
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.runtime.context import ExecutionContext


def style_neurons_select_source_only(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    del ctx
    source = _unwrap(inputs["frequency"])
    if source.get("component") != str(ModelComponent.MLP_NONLINEARITY_OUTPUT):
        raise ValueError("style-neuron selection requires mlp.nonlinearity_output")
    group_dimension = source["dimensions"][0]
    groups = source["coordinates"][group_dimension]
    source_group, target_group = params["source_group"], params["target_group"]
    if source_group not in groups or target_group not in groups:
        raise ValueError("style-neuron group is absent from frequency coordinates")
    layers = [int(value) for value in source["coordinates"]["layer"]]
    neurons = [int(value) for value in source["coordinates"]["neuron"]]
    source_values = source["values"][groups.index(source_group)]
    target_values = source["values"][groups.index(target_group)]
    candidates = [
        (
            float(source_values[layer_index][neuron_index]),
            float(target_values[layer_index][neuron_index]),
            layer,
            neuron,
        )
        for layer_index, layer in enumerate(layers)
        for neuron_index, neuron in enumerate(neurons)
    ]
    k = int(params["k"])
    if k > len(candidates):
        raise ValueError("style-neuron k exceeds coordinate count")
    ranking = str(params.get("ranking", "style_activation"))
    if ranking == "style_activation":
        source_candidates = [item for item in candidates if item[0] > 0]
        target_candidates = [item for item in candidates if item[1] > 0]
        if len(source_candidates) < k or len(target_candidates) < k:
            raise ValueError("style_activation requires k positive candidates per group")
        source_top = sorted(source_candidates, key=lambda item: (-item[0], item[2], item[3]))[:k]
        target_top = sorted(target_candidates, key=lambda item: (-item[1], item[2], item[3]))[:k]
    else:
        source_top = sorted(candidates, key=lambda item: (-(item[0] - item[1]), item[2], item[3]))[
            :k
        ]
        target_top = sorted(candidates, key=lambda item: (-(item[1] - item[0]), item[2], item[3]))[
            :k
        ]
    target_set = {(item[2], item[3]) for item in target_top}
    selected = [(item[2], item[3]) for item in source_top if (item[2], item[3]) not in target_set]
    if not selected:
        raise ValueError("source-only style-neuron selection is empty")
    grouped: dict[str, list[int]] = defaultdict(list)
    for layer, neuron in sorted(set(selected)):
        grouped[str(layer)].append(neuron)
    identity = {
        "frequency": source["scores_fingerprint"],
        "group_dimension": group_dimension,
        "source": source_group,
        "target": target_group,
        "k": k,
        "ranking": ranking,
        "layers": dict(grouped),
    }
    payload = {
        "selection_fingerprint": stable_digest(identity),
        "frequency_fingerprint": source["scores_fingerprint"],
        "model_fingerprint": source["model_fingerprint"],
        "component": source["component"],
        "activation_threshold": source["activation_threshold"],
        "group_dimension": group_dimension,
        "source_group": source_group,
        "target_group": target_group,
        "k": k,
        "ranking": ranking,
        "layers": dict(grouped),
    }
    return {
        "selection": _artifact("Selection", payload, step_id, "style_neurons.select_source_only")
    }
