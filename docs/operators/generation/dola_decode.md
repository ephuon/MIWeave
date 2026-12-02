# `dola.decode`

[English](dola_decode.md) | [中文](dola_decode_ZH.md)

Generate or score candidates by contrasting mature-layer and earlier-layer predictions.

## Minimal Usage

data has text input; generate retokenizes it. score_candidates also requires nonempty string candidates with prefix-preserving encodings. Model needs intermediate_logits, and generation additionally KV-cache support.

**Current limitation:** DolaDecodeResult is not GenerationTable; generated_text rows do not guarantee compatibility with all evaluation ports. Stop strings are removed from text but their token IDs remain. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/dola.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: baseline
  operator: dola.decode
  inputs:
    data: $env.data.prompts
  params:
    task: generate
    selection: none
    generation:
      max_new_tokens: 2
      decoding: greedy
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `diagnostics` | `DolaDiagnostics` | No; see enabling conditions below |
| `results` | `DolaDecodeResult` | Yes; see task-specific differences below |

results is DolaDecodeResult with payload.task/selection/mature_layer/premature_layers/rows; generation rows have generated_text/token_ids/finish_reason, scoring rows candidate_index/sequence_score/scored_token_count; diagnostics is optional.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `task` | `"generate"` / `"score_candidates"` | Required | generate emits generations; score_candidates teacher-forces each candidate and computes sequence scores. Both use results. |
| `selection` | `"none"` / `"fixed"` / `"dynamic"` | Required | none is a mature baseline requiring empty premature_layers; fixed needs one early depth; dynamic at least two, selecting maximum divergence per position, with candidate order breaking ties. |
| `premature_layers` | list[integer; ≥0] | `[]` | Early-exit depths: 0 means embeddings, d≥1 means block d−1; unique and below mature depth. These are not ordinary block indices. |
| `mature_layer` | integer; ≥0 or `"final"` | `"final"` | final means num_layers; integer early-exit depths range 0…num_layers. |
| `divergence` | `"jsd"` / `"reverse_jsd"` | `"jsd"` | jsd=0.5[KL(mature\|\|mixture)+KL(early\|\|mixture)]; reverse_jsd=0.5[KL(mixture\|\|mature)+KL(mixture\|\|early)]. |
| `relative_top` | number; ≥0.0; ≤1.0 | `0.1` | [0,1]; retain mature probability ≥ ratio×highest mature probability; 0 disables filtering. Not applied to selection:none. |
| `implausible_score` | number or `"negative_infinity"` or null | `null` | null/negative_infinity both use task defaults: −Infinity for generation, −1000 for candidate scoring. Finite replacements must be negative; the string does not force candidate −Infinity. |
| `generation` | `DolaGenerationParams` object (see nested definitions) or null | `null` | generate only; omission uses DolaGenerationParams defaults; see nested definitions. |
| `scoring` | `DolaScoringParams` object (see nested definitions) or null | `null` | score_candidates only; normalization:log_softmax renormalizes contrast scores, none retains them; selection:none already gives mature log probabilities. |
| `emit_diagnostics` | boolean | `false` | true emits diagnostics and potentially large sidecars for logits/jsd/APC/final scores/selected layers/tokens. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `DolaGenerationParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `max_new_tokens` | integer; >0 | `256` | Maximum new tokens; see this page's effective default when sharpness omits the entire generation object. |
| `decoding` | `"greedy"` / `"sample"` | `"greedy"` | greedy takes argmax after repetition penalty; sample additionally applies temperature/top-k/top-p. Sharpness currently supports greedy only. |
| `temperature` | number; >0.0 | `0.8` | Positive sample-only temperature; unused in greedy. |
| `top_p` | number; >0.0; ≤1.0 | `0.95` | Sample-only nucleus threshold (0,1]; 1 disables it; configurable. |
| `top_k` | integer; ≥0 | `0` | Sample only: 0 disables top-k, otherwise retain the highest k. |
| `repetition_penalty` | number; >0.0 | `1.2` | For distinct tokens already in prompt/generation, divide positive scores by this value and multiply nonpositive scores by it; also applies to greedy; 1 disables it. |
| `stop` | list[string] | `[]` | Nonempty distinct stop strings, matched against generation suffixes. DoLa strips matched text, sharpness retains it; neither trims IDs. |

#### `DolaScoringParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `normalization` | `"log_softmax"` / `"none"` | `"log_softmax"` | log_softmax renormalizes DoLa contrast scores; none leaves them unchanged; sharpness ignores this field. |

### Execution Rules and Combination Constraints

Mature logits use intermediate_logits; early representations use project_logits directly without per-layer final_norm. Contrast=mature log probability−selected early log probability; candidate sequence_score sums token scores without length normalization.

### Source Locations

[src/mi/operators/generation/dola/operator.py](../../../src/mi/operators/generation/dola/operator.py); [src/mi/operators/generation/dola/params.py](../../../src/mi/operators/generation/dola/params.py); [src/mi/operators/generation/dola/spec.py](../../../src/mi/operators/generation/dola/spec.py).
