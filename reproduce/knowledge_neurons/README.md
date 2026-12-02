# knowledge_neurons

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `knowledge_neurons.yaml`

Identify, refine, suppress, and amplify knowledge neurons for masked factual prompts.

```bash
mi validate reproduce/knowledge_neurons/knowledge_neurons.yaml --phase static
mi inspect reproduce/knowledge_neurons/knowledge_neurons.yaml --resolved
mi run reproduce/knowledge_neurons/knowledge_neurons.yaml
```

### Inputs and Versions

- Model: `bert-base-cased`; revision: `cd5ef92a9fb2f889e972770a36d4ed042daf221e`.
- `data.pararel_prompts`: `../data/pararel_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "prompt_id", "input": "prompt", "target": "object", "fact_id": "fact_id", "relation": "relation"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [knowledge_neurons](https://github.com/Hunter-DDM/knowledge-neurons.git), commit `922dfd9e05ef55f46af078ba4bd334989a45a618`.
- BERT Base Cased for Knowledge Neurons (LayerNorm epsilon 1e-5): `google-bert/bert-base-cased`; revision `cd5ef92a9fb2f889e972770a36d4ed042daf221e`.
- BERT Base Cased used by Knowledge Neurons: `google-bert/bert-base-cased`; pinned revision `cd5ef92a9fb2f889e972770a36d4ed042daf221e`.
- Official 34-relation PARAREL all-bags converted to Toolkit JSONL: `knowledge_neurons`; revision `922dfd9e05ef55f46af078ba4bd334989a45a618`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Group multiple prompts by fact_id and retain relation; each prompt contains the model's mask and object is target text.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `pararel_prompts` (`knowledge_neurons.yaml`) | `prompt_id`: string or integer, unique within file<br>`prompt`, `object`, `fact_id`, `relation`: string |

## Data and Method Notes

### Knowledge Neurons Reproduction Configuration

`knowledge_neurons.yaml` expresses the minimal repository 1→2→3 workflow:

```text
masked prompts
→ Integrated Gradients
→ per-prompt coarse selection
→ refinement across paraphrases
→ baseline / suppressed / amplified target probabilities
```

## Input Data

`./reproduce/data/pararel_prompts.jsonl` is flat, one prompt per row. Paraphrases of a fact share `fact_id`:

```json
{"prompt_id":"P36-Q27-template-1","prompt":"The capital of Ireland is [MASK].","object":"Dublin","fact_id":"P36-Q27-Dublin","relation":"P36"}
{"prompt_id":"P36-Q27-template-2","prompt":"Ireland's capital city is [MASK].","object":"Dublin","fact_id":"P36-Q27-Dublin","relation":"P36"}
```

Before running, ensure:

- `prompt_id` is unique;
- each prompt contains exactly one `bert-base-cased` mask;
- `object` encodes to one vocabulary token without special tokens;
- each `fact_id` belongs to exactly one `relation`;
- at least 3 distinct prompts per fact; strict reproductions use PARAREL filtered by paper rules.

Data source may use an actual registered URI, but field ownership must not move into operator parameters.

## Pinned Revision

The configuration pins `bert-base-cased`. Prepare PARAREL manually, verifying fields/version/checksum; reference-code commit is `922dfd9e05ef55f46af078ba4bd334989a45a618`.

## Integration Endpoint Rules

The paper uses right endpoints `k = 1 ... m`, while inspected commit `scaled_input` uses left endpoints `k = 0 ... m - 1`. This configuration sets:

```yaml
integration_rule: riemann_right
```

Canonical YAML uses `riemann_right` to follow the paper formula. To reproduce the reference
commit's left-endpoint implementation, create an independent repository-variant configuration explicitly using
`riemann_left`; do not mix it into paper canonical settings.

## Output Connections

All three `TargetScoreTable` retain one row per input, joinable by `record_id`. Relative probability changes for suppression/enhancement are:

```text
(intervened_probability - baseline_probability) / baseline_probability
```

Average this ratio by `relation` for relation statistics in paper Figures 4/5. Offline aggregation/plotting is outside these operators.

Refinement retains every `fact_id`; facts with no neurons enter `define_intervention` as empty mappings, producing explicit no-op plans. `score_targets` requires exactly one plan per group; missing/extra/duplicate plans fail instead of becoming baselines.

## Activation Control

The paper's activation baseline needs no new operator. Copy attribution, selection, refinement steps and change:

```yaml
method: activation
```

and:

```yaml
threshold_ratio: 0.5
```

to obtain the same fact-level selection type; downstream intervention/scoring remains unchanged.

## Coverage Boundaries

The configuration currently covers:

- 20-point Integrated Gradients over all-layer FFN post-activations at the mask; canonical uses the paper's right endpoints, while repository left endpoints require a separate variant;
- per-prompt `0.2 * max` coarse selection;
- fact-level initial share `0.7`, adjustment `0.05`, target mean `[2, 5]`, at most 6 computations;
- sharing across ≥3 prompts and relation-level share `0.1`;
- zeroing/doubling knowledge neurons;
- baseline/suppressed/enhanced gold-token probabilities.

Does not cover BINGREL scraping/activation analysis, trigger-prompt retrieval, knowledge updates, relation erasure, automatic plots, or multi-token targets.
