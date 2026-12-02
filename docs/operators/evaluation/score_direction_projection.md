# `score_direction_projection`

[English](score_direction_projection.md) | [中文](score_direction_projection_ZH.md)

Measure direction projections of answer-span means or the entire input's last position.

## Minimal Usage

data uses span-tagged single inputs; direction is one-dimensional with matching hidden width. Explicitly check model/provenance coordinates.

**Current limitation:** last selects from the entire input; use mean_span for answer-span means. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/persona_vectors/persona_vectors.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: monitor_evil_projection
  operator: score_direction_projection
  inputs:
    data: $env.data.monitoring_records
    direction: $steps.choose_evil_layer.direction
  params:
    component: layer.output
    layer: 19
    span_field: response_span
    token_reduction: mean_span
    projection: dot_over_direction_norm
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `direction` | `ResidualDirection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `projections` | `DirectionProjectionTable` | Yes; see task-specific differences below |

projections is DirectionProjectionTable with record_id, layer, projection, groups.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"layer.output"` | Required | Fixed layer.output: residual after the complete block. |
| `layer` | integer; ≥0 | Required | Actual capture layer, matching direction provenance. |
| `span_field` | string | Required | Named span field for mean_span. |
| `token_reduction` | `"mean_span"` / `"last"` | Required | mean_span averages span_field tokens; last selects the entire valid input's last token, not the span's last token, and ignores span_field. |
| `projection` | `"dot_over_direction_norm"` / `"cosine"` | Required | dot_over_direction_norm=(h·d)/\|\|d\|\|; cosine=(h·d)/(\|\|h\|\|\|\|d\|\|), with denominator floor 1e-30. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Forms a record vector from selected tokens, then projects onto the direction; neither modifies the model nor automatically aggregates groups.

### Source Locations

[src/mi/operators/evaluation/score_direction_projection/operator.py](../../../src/mi/operators/evaluation/score_direction_projection/operator.py); [src/mi/operators/evaluation/score_direction_projection/params.py](../../../src/mi/operators/evaluation/score_direction_projection/params.py); [src/mi/operators/evaluation/score_direction_projection/spec.py](../../../src/mi/operators/evaluation/score_direction_projection/spec.py).
