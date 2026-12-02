# `evaluate_generations`

[English](evaluate_generations.md) | [中文](evaluate_generations_ZH.md)

Compare generated text with references to compute deterministic answer accuracy.

## Minimal Usage

generations.rows aligns to data by record_id; each reference must be a nonempty string or nonempty string array.

**Current limitation:** this is text matching, without semantic equivalence, classification, or free-text factual verification. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/activation_decoding/activation_decoding.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: evaluate_answers
  operator: evaluate_generations
  inputs:
    generations: $steps.decode_with_sharpness.generations
    data: $env.data.questions
  params:
    case_sensitive: false
    strip_whitespace: true
    group_by:
    - benchmark
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `generations` | `GenerationTable` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `metrics` | `MetricTable` | Yes; see task-specific differences below |

metrics is MetricTable with group_values, record_count, sample_count, correct_count, accuracy rows; top level contains overall accuracy/count.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `match` | `"exact"` / `"contains_any"` | `"exact"` | exact matches any reference exactly; contains_any checks whether any reference is a substring of the generation. |
| `case_sensitive` | boolean | `true` | true preserves case; false casefolds both sides. |
| `strip_whitespace` | boolean or null | `null` | Strips outer whitespace from generations/references; effectively true when omitted; does not collapse internal whitespace. |
| `strip` | boolean or null | `null` | Alias for strip_whitespace; simultaneous non-null values must agree. |
| `group_by` | list[string] or null | `null` | Declared group aliases for statistics; null or [] gives overall statistics. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Uses generated_text, falling back to continuation; evaluates each generation separately, counting multiple return_index values independently.

### Source Locations

[src/mi/operators/evaluation/evaluate_generations/operator.py](../../../src/mi/operators/evaluation/evaluate_generations/operator.py); [src/mi/operators/evaluation/evaluate_generations/params.py](../../../src/mi/operators/evaluation/evaluate_generations/params.py); [src/mi/operators/evaluation/evaluate_generations/spec.py](../../../src/mi/operators/evaluation/evaluate_generations/spec.py).
