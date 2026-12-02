# `select_direction_layer`

[English](select_direction_layer.md) | [中文](select_direction_layer_ZH.md)

Select a direction layer using persona evaluation scores and coherence constraints.

## Minimal Usage

directions contains layer-tagged directions; evaluations needs exactly one row per layer at the specified strength, with coherence_mean, positive sample_count, and the objective field.

**Current limitation:** prepare a layer/strength/coherence evaluation table first; ordinary classify_generations results do not automatically acquire this format. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/persona_vectors/persona_vectors.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: choose_evil_layer
  operator: select_direction_layer
  inputs:
    directions: $steps.fit_evil_directions.directions
    evaluations: $env.assets.layer_evaluations
  params:
    strength: 2.0
    objective: maximize_trait_mean
    minimum_coherence: 50.0
    tie_break: lower_layer
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `directions` | `ResidualDirectionSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `evaluations` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `direction` | `ResidualDirection` | Yes; see task-specific differences below |
| `report` | `DirectionSelectionReport` | Yes; see task-specific differences below |

direction is the selected ResidualDirection; report.payload.rows contains layer, score, coherence, eligible, and selected.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `strength` | number | Required | Filters evaluation rows by numerically equal intervention strength; does not intervene itself. |
| `objective` | string | Required | Numeric evaluation field to maximize; current code falls back to score when absent. |
| `minimum_coherence` | number | Required | Retains only layers with coherence_mean at least this value. |
| `tie_break` | `"lower_layer"` / `"higher_layer"` | Required | lower_layer chooses smaller layer indices on ties; higher_layer chooses larger ones. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Checks unique per-layer rows and finite scores, applies the coherence gate, then maximizes the objective using tie_break.

### Source Locations

[src/mi/operators/directions/select_direction_layer/operator.py](../../../src/mi/operators/directions/select_direction_layer/operator.py); [src/mi/operators/directions/select_direction_layer/params.py](../../../src/mi/operators/directions/select_direction_layer/params.py); [src/mi/operators/directions/select_direction_layer/spec.py](../../../src/mi/operators/directions/select_direction_layer/spec.py).
