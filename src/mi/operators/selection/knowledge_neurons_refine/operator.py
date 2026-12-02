from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.runtime.context import ExecutionContext


def knowledge_neurons_refine(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    del ctx
    source = _unwrap(inputs["selections"])
    fact_group = str(params["fact_group"])
    relation_group = str(params["relation_group"])
    if (
        fact_group not in source["group_dimensions"]
        or relation_group not in source["group_dimensions"]
    ):
        raise ValueError("refinement group is absent from selection")
    relations: dict[Any, dict[Any, list[set[tuple[int, int]]]]] = {}
    order: list[Any] = []
    fact_relation: dict[Any, Any] = {}
    for record in source["records"]:
        groups = record["group_values"]
        fact, relation = groups[fact_group], groups[relation_group]
        if fact in fact_relation and fact_relation[fact] != relation:
            raise ValueError("one fact cannot belong to multiple relations")
        fact_relation[fact] = relation
        if relation not in relations:
            relations[relation] = {}
            order.append(relation)
        coordinates = {
            (int(layer), int(neuron))
            for layer, neurons in record["layers"].items()
            for neuron in neurons
        }
        relations[relation].setdefault(fact, []).append(coordinates)
    fact_output: dict[Any, dict[str, list[int]]] = {}
    relation_output: dict[Any, dict[str, list[int]]] = {}
    reports = []
    for relation in order:
        facts = relations[relation]
        share = float(params.get("initial_share", 0.7))
        max_iterations = int(params.get("max_iterations", 6))
        refined: dict[Any, set[tuple[int, int]]] = {}
        converged = False
        mean_count = 0.0
        iterations = 0
        for iteration in range(1, max_iterations + 1):
            iterations = iteration
            refined = {}
            for fact, prompts in facts.items():
                counts = Counter(coordinate for prompt in prompts for coordinate in prompt)
                threshold = max(
                    len(prompts) * share,
                    int(params.get("min_prompt_occurrences", 3)),
                )
                refined[fact] = {
                    coordinate for coordinate, count in counts.items() if count >= threshold
                }
            mean_count = sum(len(values) for values in refined.values()) / len(refined)
            if (
                float(params.get("target_mean_min", 2))
                <= mean_count
                <= float(params.get("target_mean_max", 5))
            ):
                converged = True
                break
            if iteration == max_iterations:
                break
            next_share = share + (
                -float(params.get("share_step", 0.05))
                if mean_count < float(params.get("target_mean_min", 2))
                else float(params.get("share_step", 0.05))
            )
            if next_share > 1 and math.isclose(next_share, 1.0, rel_tol=0.0, abs_tol=1e-12):
                next_share = 1.0
            if not 0 < next_share <= 1:
                raise ValueError("knowledge-neuron share iteration leaves (0, 1]")
            share = next_share
        for fact, values in refined.items():
            grouped: dict[str, list[int]] = defaultdict(list)
            for layer, neuron in sorted(values):
                grouped[str(layer)].append(neuron)
            fact_output[fact] = dict(grouped)
        fact_counts = Counter(coordinate for values in refined.values() for coordinate in values)
        relation_threshold = len(refined) * float(params.get("relation_share", 0.1))
        relation_values = {
            coordinate for coordinate, count in fact_counts.items() if count >= relation_threshold
        }
        relation_grouped: dict[str, list[int]] = defaultdict(list)
        for layer, neuron in sorted(relation_values):
            relation_grouped[str(layer)].append(neuron)
        relation_output[relation] = dict(relation_grouped)
        reports.append(
            {
                "relation_value": relation,
                "fact_count": len(facts),
                "final_share": share,
                "mean_neuron_count": mean_count,
                "iterations": iterations,
                "converged": converged,
            }
        )
    return {
        "selection": _artifact(
            "Selection",
            {"group_dimension": fact_group, "groups": fact_output},
            step_id,
            "knowledge_neurons.refine",
        ),
        "relation_selection": _artifact(
            "Selection",
            {"group_dimension": relation_group, "groups": relation_output},
            step_id,
            "knowledge_neurons.refine",
        ),
        "report": _artifact(
            "Report",
            {
                "fact_group": fact_group,
                "relation_group": relation_group,
                "relations": reports,
            },
            step_id,
            "knowledge_neurons.refine",
        ),
    }
