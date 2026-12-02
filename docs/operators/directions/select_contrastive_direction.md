# `select_contrastive_direction`

[English](select_contrastive_direction.md) | [中文](select_contrastive_direction_ZH.md)

Search contrastive directions, layers, and positions, selecting by validation performance and KL constraints.

## Minimal Usage

train_data and validation_data contain two classes of single inputs with disjoint IDs. Specify pairing:{mode:labeled,field:label}, or exactly one group value per record matching either class. target_tokens contains unique nonnegative actual vocabulary IDs.

**Current limitation:** nuisance classification reads group values; an ordinary label without corresponding groups is insufficient. Keep class definitions, tokenizer, and candidate positions consistent across training/validation. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: select_false_refusal_direction
  operator: select_contrastive_direction
  inputs:
    train_data: $env.data.false_refusal_train
    nuisance_train_data: $env.data.harmfulness_train
    validation_data: $env.data.false_refusal_validation
    target_tokens: $env.assets.refusal_start_tokens
  params:
    positive_value: over_refusal
    negative_value: harmless
    nuisance_positive_value: harmful
    nuisance_negative_value: harmless
    orthogonalization: per_candidate_projection
    token_offsets_from_end:
    - -6
    - -5
    - -4
    - -3
    - -2
    - -1
    filter_by_baseline: false
    kl_epsilon: 1.0e-06
    max_kl: 0.2
    max_source_layer_fraction: 0.8
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `nuisance_train_data` | `DatasetView` | No | `$env.data.<name>`; see record fields and spans above. |
| `target_tokens` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `train_data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `validation_data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `direction` | `ResidualDirection` | Yes; see task-specific differences below |
| `evaluations` | `DirectionCandidateTable` | Yes; see task-specific differences below |

direction is ResidualDirection; evaluations is DirectionCandidateTable with candidate scores, exclusion reasons, selected, retained_counts, and baseline_scores.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `positive_value` | string or integer or boolean | Required | Actual target-behavior class label. |
| `negative_value` | string or integer or boolean | Required | Actual control-behavior class label. |
| `nuisance_positive_value` | string or integer or boolean or null | `null` | Positive group value in additional training data for nuisance orthogonalization. |
| `nuisance_negative_value` | string or integer or boolean or null | `null` | Negative group value in additional training data for nuisance orthogonalization. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all or candidate-layer list; coordinates are fixed to layer.input. |
| `token_offsets_from_end` | list[integer] | Required | Offsets from the valid-sequence end; -1 and nonnegative 0 both mean last, -2 and 1 both mean second-to-last. Every offset must resolve to a valid position. |
| `orthogonalization` | `"none"` / `"project_out_nuisance"` / `"per_candidate_projection"` | `"none"` | none retains nuisance; project_out_nuisance and per_candidate_projection both currently compute and remove nuisance mean-difference projections per candidate layer/position. |
| `orthogonalization_lambda` | number; ≥0.0 | `1.0` | Nuisance projection multiplier; 0 retains the direction, 1 removes the full projection. |
| `normalize_orthogonalized` | boolean | `true` | true normalizes candidates; false retains scale, affecting additive-induction scores. |
| `filter_by_baseline` | boolean | `true` | true filters training/validation: positive-class baseline proxy strictly above filter_threshold, negative-class strictly below it. |
| `filter_threshold` | number | `0.0` | Baseline proxy filtering threshold, not a direct target-probability threshold. |
| `proxy_epsilon` | number; >0.0 | `1e-08` | Smoothing for proxy=log((target-token probability mass+epsilon)/(1−mass+epsilon)), also used in nuisance-projection denominators. |
| `kl_epsilon` | number; >0.0 | `1e-08` | Positive log smoothing for KL from baseline to projected distributions. |
| `max_kl` | number; ≥0.0 or null | `null` | Validation negative-class KL ceiling; null effectively means 0.1, not unlimited. |
| `min_induce_score` | number or null | `null` | Validation negative-class additive-direction proxy floor; null disables this gate. |
| `max_source_layer_fraction` | number; ≥0.0; ≤1.0 | `1.0` | Allows only layer < floor(ratio×layer count); 0 leaves no candidates. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Builds training mean differences per layer×offset; measures bypass after full-model projection removal on validation positives, and KL/single-layer additive induction on negatives. Passing candidates sort by minimum bypass, offset, then layer to select one.

### Method References

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717); [`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/directions/select_contrastive_direction/operator.py](../../../src/mi/operators/directions/select_contrastive_direction/operator.py); [src/mi/operators/directions/select_contrastive_direction/params.py](../../../src/mi/operators/directions/select_contrastive_direction/params.py); [src/mi/operators/directions/select_contrastive_direction/spec.py](../../../src/mi/operators/directions/select_contrastive_direction/spec.py).
