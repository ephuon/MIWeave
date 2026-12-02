# `evaluate_generation_quality`

[English](evaluate_generation_quality.md) | [中文](evaluate_generation_quality_ZH.md)

Compute generation n-gram entropy and reference word-frequency-vector similarity with whitespace tokenization.

## Minimal Usage

data and generations align by record_id; reference_similarity uses each group's first record's reference (string/string array). scorer may be omitted and is currently ignored.

**Current limitation:** no TF-IDF, NLTK tokenizer, or external scorer is used; differing references within a group are not compared per record. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/memit/memit_mass_edit.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: baseline_generation_quality
  operator: evaluate_generation_quality
  inputs:
    generations: $steps.baseline_generations.generations
    data: $env.data.generation_evaluation
  params:
    group_by: edit_case
    text_scope: input_and_continuation
    generated_text_normalization: nfkd_cleanup
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `generations` | `GenerationTable` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `scorer` | `Asset` | No | `$env.assets.<name>`; see object structure here/the complete configuration. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `metrics` | `MetricTable` | Yes; see task-specific differences below |

metrics is MetricTable with only group_dimension, group_rows, overall, ngram_entropy, count; top-level n-order keys repeat one overall aggregate, not independent per-order entropy.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `group_by` | string or null | `null` | Computes independently by this declared group; null pools all records. |
| `metrics` | list[`"ngram_entropy"` / `"reference_similarity"`] | `["ngram_entropy","reference_similarity"]` | ngram_entropy is empirical whitespace-tokenized n-gram entropy; reference_similarity is raw word-frequency cosine between generations and reference. |
| `ngram_orders` | list[integer; >0] | `[2,3]` | Nonempty, strictly increasing positive n orders; every generation needs at least that many whitespace tokens. |
| `ngram_weights` | list[number; >0.0] | `[0.6666666667,1.3333333333]` | Positive weights matching orders length; text score=sum(weight×entropy)/number of orders, without weight normalization. |
| `entropy_base` | number; >1.0 | `2.0` | Entropy logarithm base >1; default 2 gives bits. |
| `text_scope` | `"continuation"` / `"input_and_continuation"` | `"continuation"` | continuation uses generated text only; input_and_continuation concatenates input+generation without an added separator. |
| `generated_text_normalization` | `"none"` / `"nfkd_cleanup"` | `"none"` | none leaves text unchanged; nfkd_cleanup applies NFKD, replaces double newlines with spaces, and removes <\|endoftext\|>. No automatic lowercasing or punctuation removal. |
| `normalization` | `"none"` / `"nfkd_cleanup"` or null | `null` | Normalization alias; a non-null value takes effect and must agree with an explicitly non-none canonical value. |
| `reference_similarity` | boolean or null | `null` | This boolean compatibility field is ignored; only metrics determines whether computation occurs. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Entropy averages texts within groups; similarity concatenates group generations into one frequency vector against the first record's reference. overall weights groups equally, not by sample_count.

### Source Locations

[src/mi/operators/evaluation/evaluate_generation_quality/operator.py](../../../src/mi/operators/evaluation/evaluate_generation_quality/operator.py); [src/mi/operators/evaluation/evaluate_generation_quality/params.py](../../../src/mi/operators/evaluation/evaluate_generation_quality/params.py); [src/mi/operators/evaluation/evaluate_generation_quality/spec.py](../../../src/mi/operators/evaluation/evaluate_generation_quality/spec.py).
