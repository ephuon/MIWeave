# `knowledge_neurons.refine`

[English](knowledge_neurons_refine.md) | [中文](knowledge_neurons_refine_ZH.md)

Aggregate prompts for the same fact and select fact- and relation-shared knowledge neurons.

## Minimal Usage

selection is per record; group_dimensions includes fact_group/relation_group, records have group_values/layers. Each fact belongs to exactly one relation.

**Current limitation:** knowledge-neuron coverage refinement is not a general lossless records converter. General execution does not automatically run multigroup outputs separately. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/knowledge_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: refine
  operator: knowledge_neurons.refine
  inputs:
    selections: $steps.select.selection
  params:
    fact_group: fact_id
    relation_group: relation
    initial_share: 0.5
    share_step: 0.1
    target_mean_min: 0
    target_mean_max: 100
    max_iterations: 2
    min_prompt_occurrences: 1
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `selections` | `Selection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `relation_selection` | `Selection` | Yes; see task-specific differences below |
| `report` | `Report` | Yes; see task-specific differences below |
| `selection` | `Selection` | Yes; see task-specific differences below |

selection is fact groups→layers Selection; relation_selection is relation groups→layers Selection; report has final_share, mean_neuron_count, iterations, converged per relation.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `fact_group` | string | Required | Fact group alias; multiple prompts for one fact determine shared neurons. |
| `relation_group` | string | Required | Relation alias, distinct from fact_group; one relation per fact. |
| `initial_share` | number; >0.0; ≤1.0 | `0.7` | Initial within-fact prompt coverage fraction (0,1]. |
| `share_step` | number; >0.0; <1.0 | `0.05` | Coverage adjustment step (0,1). |
| `target_mean_min` | number; ≥0.0 | `2.0` | Inclusive desired lower bound on mean fact-neuron count per relation. |
| `target_mean_max` | number; ≥0.0 | `5.0` | Desired upper bound, at least the lower bound. |
| `max_iterations` | integer; >0 | `6` | Maximum adjustments per relation; may return converged:false at the limit. |
| `min_prompt_occurrences` | integer; >0 | `3` | Minimum prompt occurrences per fact, jointly enforced with share×prompt count. |
| `relation_share` | number; >0.0; ≤1.0 | `0.1` | Minimum fact coverage for relation-level selections, in (0,1]. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Iterates per relation: retain coordinates occurring ≥ max(prompt count×share,min_prompt_occurrences) per fact. Decrease share below the mean-count lower bound, increase it above the upper; out-of-range share fails. Aggregate relation selections by fact coverage afterward.

### Source Locations

[src/mi/operators/selection/knowledge_neurons_refine/operator.py](../../../src/mi/operators/selection/knowledge_neurons_refine/operator.py); [src/mi/operators/selection/knowledge_neurons_refine/params.py](../../../src/mi/operators/selection/knowledge_neurons_refine/params.py); [src/mi/operators/selection/knowledge_neurons_refine/spec.py](../../../src/mi/operators/selection/knowledge_neurons_refine/spec.py).
