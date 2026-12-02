# `select_probe_ranked_candidates`

[English](select_probe_ranked_candidates.md) | [中文](select_probe_ranked_candidates_ZH.md)

Select candidates per group using probe-predicted positive-class probabilities.

## Minimal Usage

candidates/predictions must match the entire prediction domain, order/content fingerprints when present, and exactly one prediction per candidate.

**Current limitation:** train_probe normally emits multiple coordinates/variants. Explicitly select one coordinate and conditional predictions first; no automatic multi-probe aggregation. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/llmsknow/llmsknow.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: choose_probe_answer
  operator: select_probe_ranked_candidates
  inputs:
    predictions: $steps.train_correctness_probe.predictions
    candidates: $env.data.probe_candidates
  params:
    group_by: question_id
    positive_label: 1
    candidate_id_field: sample_id
    eligibility_field: valid_exact_answer
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `candidates` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `predictions` | `ProbePredictions` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `selections` | `CandidateSelectionTable` | Yes; see task-specific differences below |

selections is CandidateSelectionTable with group, record_id, candidate_id, probability, candidate_order, eligible_count.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `group_by` | string | Required | Field/declared group alias for independently selecting one candidate per group. |
| `positive_label` | string or integer or boolean | Required | Class probability to read from the probability dictionary, not a hard prediction. |
| `candidate_id_field` | string | Required | Required candidate ID field, copied unchanged. |
| `eligibility_field` | string or null | `null` | Optional boolean eligibility field; configured fields retain truthy records only and exclude missing values. |
| `tie_break` | `"candidate_id_ascending"` / `"candidate_order"` | `"candidate_order"` | candidate_order follows prediction rows; candidate_id_ascending compares ID strings lexicographically, e.g. 10 before 2. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Selects maximum positive-class probability among eligible candidates per group. Every group needs an eligible candidate; nonfinite probabilities fail.

### Source Locations

[src/mi/operators/probing/select_probe_ranked_candidates/operator.py](../../../src/mi/operators/probing/select_probe_ranked_candidates/operator.py); [src/mi/operators/probing/select_probe_ranked_candidates/params.py](../../../src/mi/operators/probing/select_probe_ranked_candidates/params.py); [src/mi/operators/probing/select_probe_ranked_candidates/spec.py](../../../src/mi/operators/probing/select_probe_ranked_candidates/spec.py).
