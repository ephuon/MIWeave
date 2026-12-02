# `score_model`

[English](score_model.md) | [中文](score_model_ZH.md)

Compute autoregressive-model negative log-likelihood and perplexity, optionally with activation interventions.

## Minimal Usage

Each record has at least two valid tokens; text is retokenized preferentially when present, otherwise single-window layout is used. Optional planlist uses shared forward-plan execution.

**Current limitation:** all shared-executor plans apply together, without separate group_value runs. Noncontiguous masks are compressed to valid IDs; use contiguous layouts for span scoring/physical-position plans to preserve coordinates. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/actadd_transformers.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: baseline_score
  operator: score_model
  inputs:
    data: $env.data.prompts
  params:
    metrics:
    - mean_nll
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
| `token_scores` | `TokenScoreTable` | No; see enabling conditions below |

scores is ScoreTable with record_id, mean_nll, perplexity, group_values; token_scores is TokenScoreTable with record_id and nll arrays, whose first entry predicts the second sequence token.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `metrics` | list[`"mean_nll"` / `"perplexity"`] | `["mean_nll","perplexity"]` | Declared mean_nll/perplexity list must be nonempty and unique; implementation always emits both regardless of selection. |
| `group_by` | string or null | `null` | Currently ignored; results remain per record without grouped summaries. |
| `return_token_scores` | boolean | `false` | true additionally emits token_scores with all continuation-position NLL arrays; false omits the port. |
| `exclude_intervention_positions` | boolean | `false` | Currently ignored; true does not exclude intervened positions. |
| `max_input_tokens_per_group` | integer; >0 or null | `null` | Currently ignored; no token-budget truncation. |
| `score_span_field` | string or null | `null` | Optional named token span; averages only targets with index>0 inside it. Requires layout and exactly one nonempty valid span; unsupported with text retokenization. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Teacher forcing predicts t from t−1 logits; mean_nll averages every valid token except the first, perplexity=exp(mean_nll). score_span_field changes only record means; token_scores retains the full array.

### Source Locations

[src/mi/operators/evaluation/score_model/operator.py](../../../src/mi/operators/evaluation/score_model/operator.py); [src/mi/operators/evaluation/score_model/params.py](../../../src/mi/operators/evaluation/score_model/params.py); [src/mi/operators/evaluation/score_model/spec.py](../../../src/mi/operators/evaluation/score_model/spec.py).
