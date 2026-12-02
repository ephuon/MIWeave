# `score_activation_replacements`

[English](score_activation_replacements.md) | [中文](score_activation_replacements_ZH.md)

Compute language-model loss with specified activation replacements; run a separate baseline for comparison.

## Minimal Usage

replacements is ActivationReplacementSet with nonempty targets containing layer, token_selector, features:[{feature_index,reference_value}]; supplied model/tokenizer fingerprints must match.

**Current limitation:** feature_index is a residual dimension, not an MLP neuron. Returned plans are operator-specific replacement descriptions, not necessarily consumable by general generate_text. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/massive_activations/massive_activations.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: zero_massive_activations
  operator: score_activation_replacements
  inputs:
    data: $env.data.wikitext
    replacements: $env.assets.llama2_7b_massive_replacements
  params:
    replacement: zero
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `replacements` | `ActivationReplacementSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `planlist` | `InterventionPlanList` | Yes; see task-specific differences below |
| `scores` | `ScoreTable` | Yes; see task-specific differences below |

scores is per-record ScoreTable with mean_nll, perplexity, token_count, groups; planlist records dedicated activation_replacement plans and provenance.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `replacement` | `"zero"` / `"reference"` | Required | zero writes 0 to target features; reference writes reference_value. |
| `metrics` | list[`"mean_nll"` / `"perplexity"`] | `["mean_nll","perplexity"]` | Currently ignored; always emits mean_nll and perplexity. |
| `group_by` | string or null | `null` | Currently ignored; copies record groups without producing grouped metrics. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Captures original layer.output, resolves target selectors, installs every replacement together, and teacher-forces scoring. first_valid selects the first valid position; max_abs_token selects the token containing the largest absolute token×feature entry, skipping that target if it is first and skip_if_first:true.

### Source Locations

[src/mi/operators/evaluation/score_activation_replacements/operator.py](../../../src/mi/operators/evaluation/score_activation_replacements/operator.py); [src/mi/operators/evaluation/score_activation_replacements/params.py](../../../src/mi/operators/evaluation/score_activation_replacements/params.py); [src/mi/operators/evaluation/score_activation_replacements/spec.py](../../../src/mi/operators/evaluation/score_activation_replacements/spec.py).
