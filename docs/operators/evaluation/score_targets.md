# `score_targets`

[English](score_targets.md) | [中文](score_targets_ZH.md)

Compute masked-language-model probabilities for specified target tokens.

## Minimal Usage

Each input has exactly one model mask and a single-token target. Optional planlist must be structured InterventionPlanList.

**Current limitation:** score_model autoregressive NLL cannot replace masked-target probability. This operator really does select groups per record, unlike shared general generation/scoring. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/knowledge_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: baseline
  operator: score_targets
  inputs:
    data: $env.data.prompts
  params:
    metrics:
    - probability
    - log_probability
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `planlist` | `InterventionPlanList` | No | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `scores` | `ScoreTable` | Yes; see task-specific differences below |

scores is ScoreTable with target ID, requested probabilities, group_values, intervention_group_value, intervention_applied, plus planlist_fingerprint and grouping dimensions.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `target_field` | string | `"target"` | _masked_record always reads mapped target; this parameter is ignored. Map custom source fields through data fields.target. |
| `group_by` | string or null | `null` | Currently ignored; no metrics aggregated by this field. |
| `metrics` | list[`"probability"` / `"log_probability"`] | `["probability"]` | probability: target softmax probability; log_probability: natural log probability. Nonempty unique requests may include both. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Scores the unique mask; optional unit plans accept only tokens:prediction and zero/scale. Dedicated grouping matches exactly one plan by record group_dimension; ungrouped inputs require exactly one plan.

### Source Locations

[src/mi/operators/evaluation/score_targets/operator.py](../../../src/mi/operators/evaluation/score_targets/operator.py); [src/mi/operators/evaluation/score_targets/params.py](../../../src/mi/operators/evaluation/score_targets/params.py); [src/mi/operators/evaluation/score_targets/spec.py](../../../src/mi/operators/evaluation/score_targets/spec.py).
