# `classify_generations`

[English](classify_generations.md) | [中文](classify_generations_ZH.md)

Classify generated text using a fixed scorer and summarize target-class proportions.

## Minimal Usage

data and generations must have matching record sets, with unique (record_id,return_index). scorer is a structured Asset supporting keywords or precomputed predictions only.

**Current limitation:** keyword probability is 1 for a keyword hit and 0 otherwise, not calibrated model confidence. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: evaluate_safety
  operator: classify_generations
  inputs:
    generations: $steps.generate_mitigated.generations
    data: $env.data.evaluation_prompts
    scorer: $env.assets.safety_classifier
  params:
    target_label: safe
    group_by:
    - benchmark
    - category
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `generations` | `GenerationTable` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `scorer` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `classification` | `GenerationClassificationTable` | Yes; see task-specific differences below |

classification is GenerationClassificationTable with label, probability, is_target rows; metrics contains record_count, sample_count, target_count, target_rate, and standard_error.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `target_label` | string | Required | Label whose hit rate is measured; must belong to scorer.label_space. |
| `group_by` | list[string] | `[]` | Computes target_rate for these data-field/group combinations; every return_index counts as a sample. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Classifies each sample and computes grouped target-label rates and Bernoulli standard errors; does not load or execute external classifiers automatically.

scorer requires nonempty unique `label_space:[labels...]`, including target_label. Two execution formats:

```yaml
# Keyword example: labels keys must belong to label_space.
kind: keyword
label_space: [positive, negative]
labels:
  positive: [good]
  negative: [bad]
```

Keyword scores count case-insensitive substring occurrences; highest count wins, with lexicographically larger labels breaking ties. Zero hits still select by this rule, with probability=0.

```yaml
label_space: [positive, negative]
predictions:
  'record-1:0': {label: positive, probability: 0.9}
```

Predictions look up `record_id:return_index` first, falling back to `record_id`; labels must be in label_space and probabilities finite within [0,1].

### Method References

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717); [`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/evaluation/classify_generations/operator.py](../../../src/mi/operators/evaluation/classify_generations/operator.py); [src/mi/operators/evaluation/classify_generations/params.py](../../../src/mi/operators/evaluation/classify_generations/params.py); [src/mi/operators/evaluation/classify_generations/spec.py](../../../src/mi/operators/evaluation/classify_generations/spec.py).
