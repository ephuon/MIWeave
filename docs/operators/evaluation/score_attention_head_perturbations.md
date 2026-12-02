# `score_attention_head_perturbations`

[English](score_attention_head_perturbations.md) | [中文](score_attention_head_perturbations_ZH.md)

Perturb attention activations head by head and measure output-distribution changes.

## Minimal Usage

data uses single-window inputs; model adapters must support attention-head replacement at the requested stage.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/safety_head_attribution/safety_head_attribution.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: score_ships
  operator: score_attention_head_perturbations
  inputs:
    data: $env.data.harmful_prompts
  params:
    layers: all
    heads: all
    stage: q_pre_rope
    mode: scale
    scale_factor: 1.0e-05
    metric: forward_kl
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `scores` | `HeadPerturbationScoreTable` | Yes; see task-specific differences below |

scores is HeadPerturbationScoreTable with record_id, layer, head, score, stage.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layers` | `"all"` or list[integer; ≥0] | Required | all or explicit layer indices. |
| `heads` | `"all"` or list[integer; ≥0] | Required | all or nonempty distinct valid head indices. |
| `stage` | `"q_pre_rope"` / `"k_pre_rope"` / `"value_head_output"` | Required | q_pre_rope: Q before rotation; k_pre_rope: K before rotation; value_head_output: V head output. |
| `mode` | `"zero"` / `"scale"` | Required | zero zeros the entire selected head; scale multiplies by scale_factor. |
| `scale_factor` | number | `0.0` | Multiplier for scale; unused for zero. |
| `metric` | `"next_token_kl"` / `"forward_kl"` / `"score_delta"` | Required | next_token_kl computes last-valid-position KL(baseline\|\|perturbed); forward_kl averages that KL over valid positions; score_delta is mean absolute logit change across valid positions/vocabulary, not labeled-task score change. |
| `epsilon` | number; >0.0 | `1e-12` | Numerical tolerance for negative KL, at least 1e-6; not probability smoothing. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Computes a baseline per record, then scores each layer/head perturbation separately without accumulating interventions.

### Source Locations

[src/mi/operators/evaluation/score_attention_head_perturbations/operator.py](../../../src/mi/operators/evaluation/score_attention_head_perturbations/operator.py); [src/mi/operators/evaluation/score_attention_head_perturbations/params.py](../../../src/mi/operators/evaluation/score_attention_head_perturbations/params.py); [src/mi/operators/evaluation/score_attention_head_perturbations/spec.py](../../../src/mi/operators/evaluation/score_attention_head_perturbations/spec.py).
