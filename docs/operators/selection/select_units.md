# `select_units`

[English](select_units.md) | [中文](select_units_ZH.md)

Select neurons from unit scores by threshold or top-k.

## Minimal Usage

scores is UnitScores with record_id, group_values, layers (layer→scores), retaining original grouping semantics.

**Current limitation:** per:global does not convert records to global layers. Direct define_intervention consumption fails despite static type compatibility. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/knowledge_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: select
  operator: select_units
  inputs:
    scores: $steps.attribute.scores
  params:
    threshold_ratio: 0.2
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `scores` | `UnitScores` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `selection` | `Selection` | Yes; see task-specific differences below |

selection is Selection with payload.records containing record_id/group_values/layers, plus component, source_method, group_dimensions.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `threshold` | number or null | `null` | Absolute score floor, mutually exclusive with threshold_ratio/top_k. |
| `threshold_ratio` | number; >0.0; ≤1.0 or null | `null` | Retains score ≥ ratio×record cross-layer maximum signed score; effectively 0.2 if all three selectors are omitted. |
| `threshold_mode` | `"absolute"` / `"relative"` or null | `null` | absolute/relative both validate but are ignored; threshold/threshold_ratio determines the actual rule. |
| `top_k` | integer; >0 or null | `null` | Top k across layers per record; descending scores then ascending layer/neuron. |
| `per` | `"record"` / `"group"` / `"global"` or null | `null` | record/group/global currently all select per record, without group/global merging. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Specify at most one selector. Scores remain signed, without absolute values or per-layer normalization; ratio=0.2 does not select 20% of units.

### Source Locations

[src/mi/operators/selection/select_units/operator.py](../../../src/mi/operators/selection/select_units/operator.py); [src/mi/operators/selection/select_units/params.py](../../../src/mi/operators/selection/select_units/params.py); [src/mi/operators/selection/select_units/spec.py](../../../src/mi/operators/selection/select_units/spec.py).
