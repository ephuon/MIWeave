# `cooccurrence.measure_factual_cooccurrence`

[English](cooccurrence_measure_factual_cooccurrence.md) | [中文](cooccurrence_measure_factual_cooccurrence_ZH.md)

Count corpus co-occurrences of factual subjects and objects and evaluate model answers.

## Minimal Usage

facts/all_facts/corpus are checksummed DatasetViews; protocol and three frozen NLTK assets are required. facts needs uid, source_index, subj, rel_id, truncated_input, output; all_facts at least subj/rel_id/output; corpus needs text.

**Current limitation:** counts use normalized corpus chunks, not total original-document occurrences. Entities longer than three normalized words cannot match these n-grams. This is not an arbitrary-data general factual scorer. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backend: `transformers`. Real models must also satisfy data, coordinate, and capability requirements here; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/impact_of_cooccurrence/impact_of_cooccurrence_repository_variant.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: measure_cooccurrence
  operator: cooccurrence.measure_factual_cooccurrence
  inputs:
    facts: $env.data.facts
    all_facts: $env.data.all_facts
    corpus: $env.data.corpus
    protocol: $env.assets.protocol
    nltk_punkt: $env.assets.nltk_punkt
    nltk_punkt_tab: $env.assets.nltk_punkt_tab
    nltk_stopwords: $env.assets.nltk_stopwords
  params:
    model_source: EleutherAI/gpt-neo-125m
    model_revision: 21def0189f5705e2521767faed922f1f15e7d7db
    tokenizer_revision: 21def0189f5705e2521767faed922f1f15e7d7db
    expected_fact_count: 256
    expected_document_count: 10000
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `facts` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `all_facts` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `corpus` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `protocol` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `nltk_punkt` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `nltk_punkt_tab` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `nltk_stopwords` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `report` | `FactualCooccurrenceReport` | Yes; see task-specific differences below |

report is FactualCooccurrenceReport; records include probabilities, hits@1/10/100, subject/object/joint chunk counts and bins; aggregates contain binned statistics and uncertainty.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `model_source` | string | Required | Model/tokenizer source strings in protocol. |
| `model_revision` | string | Required | Actual model revision, matching protocol. |
| `tokenizer_revision` | string | Required | Actual tokenizer revision, matching protocol. |
| `expected_fact_count` | integer; >0 | Required | Exact fact count; unique UIDs must match protocol selection.uids order. |
| `expected_document_count` | integer; >0 | Required | Exact corpus document count, not chunk count. |
| `batch_size` | integer; >0 | `8` | Positive model-scoring batch size. |
| `max_length` | integer; >0 | `128` | Maximum complete prompt+single-token answer+EOS length; overflow fails without truncation; right-pad to this length. |
| `chunk_tokens` | integer; >0 | `2048` | Maximum NLTK-normalized words per chunk, not model-tokenizer tokens. |
| `corpus_text_field` | string | `"text"` | Nonempty corpus text field. |
| `bins` | list[integer; ≥0] | `[0,10,100,1000,10000,100000]` | Nonempty, strictly increasing nonnegative count boundaries, binned with numpy.digitize. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

English NLTK tokenization, lowercasing, stopword/specified-punctuation removal; enumerate 1–3 grams per chunk, counting subject/object/joint presence once each. Predict space-prefixed single-token objects at the last prompt position; probabilities use original logits, while hits rankings exclude stopwords and other correct objects for the same subject/relation.

protocol.schema_version must be impact-of-cooccurrence-protocol/v1; model/tokenizer match parameters; resources contains exactly facts_sha256/all_facts_sha256/corpus_sha256 without sha256: prefixes; selection.uids matches fact order. See [dedicated preparation](../../../reproduce/impact_of_cooccurrence/README.md#data-preparation) for NLTK assets; execution does not download resources.

### Source Locations

[src/mi/operators/evaluation/cooccurrence/operator.py](../../../src/mi/operators/evaluation/cooccurrence/operator.py); [src/mi/operators/evaluation/cooccurrence/params.py](../../../src/mi/operators/evaluation/cooccurrence/params.py); [src/mi/operators/evaluation/cooccurrence/spec.py](../../../src/mi/operators/evaluation/cooccurrence/spec.py).
