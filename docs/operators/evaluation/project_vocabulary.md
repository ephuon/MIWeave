# `project_vocabulary`

[English](project_vocabulary.md) | [中文](project_vocabulary_ZH.md)

Project hidden representations at specified layers into vocabulary space to inspect intermediate predictions.

## Minimal Usage

data uses single-window inputs; model must implement intermediate_logits (model final_norm followed by original output head). Retain candidate fields in records.

**Current limitation:** all_valid does not emit one row per token; only the selection's last token is used. Ensure candidate IDs are in vocabulary; strings must encode to one token. Omit tokens position/scope: the capture helper rejects these keys. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/llm_latent_language/llm_latent_language.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: project_latent_vocabulary
  operator: project_vocabulary
  inputs:
    data: $env.data.translation_and_cloze
  params:
    tokens:
      mode: last
    candidate_token_fields:
      english: english_token_ids
      target_language: target_token_ids
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `projections` | `VocabularyProjectionTable` | Yes; see task-specific differences below |

projections is VocabularyProjectionTable with layer, top_tokens (ID/text/logit/probability/rank), entropy_bits, candidate_masses, and groups.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"layer.output"` | `"layer.output"` | Fixed to layer.output. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all or target layer list; projects each layer independently. |
| `tokens` | `TokenSelectorParams` object (see nested definitions) | `{"mode":"last","field":null,"position":null,"scope":null}` | TokenSelectorParams supports {mode:last}, {mode:all_valid}, {mode:span,field:answer_span}. Ultimately only the last selected token is used; explicit position/scope passes parameter validation but fails in the capture helper. |
| `normalization` | `"model_final_norm"` | `"model_final_norm"` | Fixed model_final_norm: uses the model's actual final normalization. |
| `head` | `"model_output"` | `"model_output"` | Fixed model_output: uses the model's actual vocabulary output head. |
| `top_k` | integer; >0 | `10` | Returns up to k highest-probability tokens per row, capped by vocabulary size; ascending token IDs break ties. |
| `candidate_token_fields` | Object | `{}` | Display name→record field, or display name→{field:field name}. Each field contains an array of unique actual token IDs/single-token strings; sums their probabilities. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `TokenSelectorParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` or null | `null` | last selects the last valid token; span a named span; all_valid all valid tokens; null resolves with other fields per this page. Projection ultimately uses only the last selected vector. |
| `field` | string or null | `null` | Named span field for mode:span, declared in data. Projection ultimately uses only the last selected vector. |
| `position` | `"last"` / `"all"` or null | `null` | Although the parameter model allows this key, the capture helper rejects it; omit it and select with mode/field. |
| `scope` | `"input"` / `"prefill"` / `"generated"` or null | `null` | Although the parameter model allows this key, the capture helper rejects it; omit it and select with mode/field. |

### Execution Rules and Combination Constraints

Applies the original final_norm/output head to the last selected vector per layer, computing probabilities, full-vocabulary entropy_bits, and candidate probability masses.

### Method References

[*Do Llamas Work in English? On the Latent Language of Multilingual Transformers*](https://aclanthology.org/2024.acl-long.820/); [`d0e4f292f204d69bf9bc51cbe35e73e4f66e896f`](https://github.com/epfl-dlab/llm-latent-language/commit/d0e4f292f204d69bf9bc51cbe35e73e4f66e896f). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/evaluation/project_vocabulary/operator.py](../../../src/mi/operators/evaluation/project_vocabulary/operator.py); [src/mi/operators/evaluation/project_vocabulary/params.py](../../../src/mi/operators/evaluation/project_vocabulary/params.py); [src/mi/operators/evaluation/project_vocabulary/spec.py](../../../src/mi/operators/evaluation/project_vocabulary/spec.py).
