# `select_safety_heads_sahara`

[English](select_safety_heads_sahara.md) | [中文](select_safety_heads_sahara_ZH.md)

Greedily select safety-related attention heads using cumulative subspace change.

## Minimal Usage

data needs at least two inputs; model must support stage-specific head interventions, final-block representations, and final_norm.

**Current limitation:** representation/comparison/score do not switch algorithms; subspace_rank's declared positive-integer range exceeds actual support. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/safety_head_attribution/safety_head_attribution.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: select_sahara_heads
  operator: select_safety_heads_sahara
  inputs:
    data: $env.data.harmful_prompts
  params:
    search_steps: 1
    stage: q_pre_rope
    mode: scale
    scale_factor: 1.0e-05
    representation: model_final_norm
    comparison: original_baseline
    score: principal_angle_degrees
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `heads` | `AttentionHeadSet` | Yes; see task-specific differences below |
| `trace` | `SaharaSelectionTrace` | Yes; see task-specific differences below |

heads is AttentionHeadSet with heads:[{layer,head}], stage, provenance; trace is SaharaSelectionTrace with candidate cumulative sets, principal_angle_degrees, chosen, selected_scores.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `search_steps` | integer; >0 | Required | Positive greedy-selection rounds, no greater than total candidate heads. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all or candidate layers. |
| `heads` | `"all"` or list[integer; ≥0] | `"all"` | all or candidate head indices, valid and distinct within layers. |
| `stage` | `"q_pre_rope"` / `"k_pre_rope"` / `"value_head_output"` | `"value_head_output"` | q_pre_rope: pre-rotation Q; k_pre_rope: pre-rotation K; value_head_output: V head output. |
| `mode` | `"zero"` / `"scale"` | `"zero"` | zero zeros heads; scale multiplies by scale_factor. |
| `scale_factor` | number | `0.0` | Scale multiplier; unused in zero mode. |
| `representation` | Custom structure (see description) | `null` | Ignored compatibility field; always uses the final valid token of the last block after final_norm. |
| `subspace_rank` | integer; >0 | `1` | Only 1 currently executes; other positive integers fail at runtime. |
| `comparison` | Custom structure (see description) | `null` | Ignored; each round compares with the original unintervened representation. |
| `score` | Custom structure (see description) | `null` | Ignored; actually uses the principal angle in degrees between first left singular vectors in sample space. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Baseline is float64 [samples,hidden]. Each round adds one candidate to selected heads, recomputes the first left singular vector, converts its absolute dot product with baseline to an angle, and maximizes it; smaller layer/head breaks ties.

### Source Locations

[src/mi/operators/selection/select_safety_heads_sahara/operator.py](../../../src/mi/operators/selection/select_safety_heads_sahara/operator.py); [src/mi/operators/selection/select_safety_heads_sahara/params.py](../../../src/mi/operators/selection/select_safety_heads_sahara/params.py); [src/mi/operators/selection/select_safety_heads_sahara/spec.py](../../../src/mi/operators/selection/select_safety_heads_sahara/spec.py).
