# `activation_sharpness_decode`

[English](activation_sharpness_decode.md) | [中文](activation_sharpness_decode_ZH.md)

Adjust generation or candidate-answer scores using prompt-position activation entropy.

## Minimal Usage

data has ordinary input; scoring additionally needs nonempty candidates. Model must expose lm_head, applied directly to info_layer layer.output without final_norm.

**Current limitation:** omitting generation produces only 1 token, while generation:{} expands nested max_new_tokens:256. Greedy ignores temperature/top_k/top_p; repetition_penalty/stop work, retaining stop text. Candidate scoring ignores DoLa/relative_top/scoring options. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/activation_decoding/activation_decoding.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: decode_with_sharpness
  operator: activation_sharpness_decode
  inputs:
    data: $env.data.questions
  params:
    task: generate
    info_layer: 26
    sharpness_scope: prompt_only
    alpha: 0.5
    generation:
      max_new_tokens: 256
      decoding: greedy
      repetition_penalty: 1.2
      stop:
      - '


        '
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `candidate_scores` | `CandidateScoreTable` | No; see enabling conditions below |
| `diagnostics` | `SharpnessDecodeDiagnostics` | Yes; see task-specific differences below |
| `generations` | `GenerationTable` | No; see enabling conditions below |

generations is GenerationTable; candidate_scores is CandidateScoreTable with base_score, sharpness_penalty, score, joint_token_count; diagnostics is SharpnessDecodeDiagnostics with prompt entropy mean/maximum.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `task` | `"generate"` / `"score_candidates"` | Required | generate or score_candidates emits generations or candidate_scores respectively; diagnostics always exists. |
| `info_layer` | integer; ≥0 | Required | Zero-based block layer for vocabulary-token positional entropy. |
| `projection` | `"raw_model_output_head"` | `"raw_model_output_head"` | Fixed raw_model_output_head: directly lm_head(hidden). |
| `prompt_scope` | `"all_valid"` | `"all_valid"` | Fixed all_valid: every valid original-prompt position. |
| `sharpness_scope` | `"prompt_only"` / `"joint_teacher_forced"` or null | `null` | Omission effectively means prompt_only for generate, joint_teacher_forced for score_candidates; explicit values must match the task. |
| `sharpness` | `"prompt_position_entropy"` | `"prompt_position_entropy"` | Fixed prompt_position_entropy: position-axis softmax and natural-log entropy per vocabulary token. |
| `alpha` | number; ≥0.0 | Required | Nonnegative entropy penalty: score=base−alpha×entropy; 0 disables it. |
| `relative_top` | number; >0.0; ≤1.0 | `0.1` | (0,1]: generation retains mature probability ≥ ratio×maximum; unused in candidate scoring. |
| `base_method` | `"mature"` / `"dola_dynamic"` | `"mature"` | mature uses final log probability; dola_dynamic contrasts an early layer during generation. Candidate scoring always uses mature and ignores this setting. |
| `premature_layers` | list[integer; ≥0] | `[]` | Only dola_dynamic generation: ordinary block indices via hidden_states[layer+1], nonempty and valid; differs from dola.decode early-exit depths. |
| `mature_layer` | integer; ≥0 or `"final"` | `"final"` | dola_dynamic generation accepts only final or num_layers; other branches currently ignore this. |
| `dola_divergence` | `"jsd"` / `"reverse_jsd"` | `"jsd"` | Accepts jsd/reverse_jsd declarations, but dola_dynamic generation currently always uses reverse_jsd. |
| `generation` | `DolaGenerationParams` object (see nested definitions) or null | `null` | generate only; currently decoding:greedy is required and sample fails. See nested definitions/limitations. |
| `scoring` | `DolaScoringParams` object (see nested definitions) or null | `null` | score_candidates only; normalization is ignored and scores always sum mature log_softmax candidate-token scores. |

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

Generation precomputes vocabulary-wise prompt positional entropy and subtracts the same penalty each greedy step. Candidate scoring recomputes entropy on each joint prompt+candidate, subtracting summed candidate-token entropy penalties.

### Source Locations

[src/mi/operators/generation/activation_sharpness_decode/operator.py](../../../src/mi/operators/generation/activation_sharpness_decode/operator.py); [src/mi/operators/generation/activation_sharpness_decode/params.py](../../../src/mi/operators/generation/activation_sharpness_decode/params.py); [src/mi/operators/generation/activation_sharpness_decode/spec.py](../../../src/mi/operators/generation/activation_sharpness_decode/spec.py).
