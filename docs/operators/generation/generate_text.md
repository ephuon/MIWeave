# `generate_text`

[English](generate_text.md) | [中文](generate_text_ZH.md)

Generate greedily or with top-k/nucleus sampling, optionally applying scheduled direction interventions.

## Minimal Usage

data has ordinary single inputs, exactly one encoded window each, with optional model/planlist. Generation continues after the full valid prompt without automatically truncating at answer spans.

**Current limitation:** sample seeds include step_id, record_id, return_index, so steps with equal runtime seeds do not share random sequences. All planlist plans apply together, not by group. Uncached direction-addition decode currently targets the first token; see define_intervention. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/activation_additions/activation_additions.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: generate_baseline
  operator: generate_text
  inputs:
    data: $env.data.generation_prompts
  params:
    strategy: sample
    max_new_tokens: 40
    top_p: 0.3
    frequency_penalty: 1.0
    num_return_sequences: 5
    emit_trace: true
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `planlist` | `InterventionPlanList` | No | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `generations` | `GenerationTable` | Yes; see task-specific differences below |
| `trace` | `GenerationTrace` | No; see enabling conditions below |

generations is GenerationTable with record_id, return_index, group_values/groups, generated_token_ids/generated_ids, generated_text/continuation, finish_reason (length/eos), input; trace is optional GenerationTrace.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `strategy` | `"greedy"` / `"sample"` or null | `null` | greedy selects highest logits; sample draws from filtered probabilities. |
| `decoding` | `"greedy"` / `"sample"` or null | `null` | Alias for strategy; simultaneous values must agree. Both omitted effectively means greedy. |
| `max_new_tokens` | integer; >0 | `10` | Maximum new tokens per returned sequence, excluding prompt; EOS may stop early. |
| `max_total_tokens` | integer; >0 or null | `null` | Optional total valid prompt+new-token cap, greater than every prompt length; uses the smaller new-token limit. |
| `stop_on_eos` | boolean | `true` | true stops after EOS, requiring tokenizer EOS; IDs retain EOS while text decoding skips special tokens. |
| `temperature` | number; >0.0 | `1.0` | Sample only: divide logits by positive temperature; smaller concentrates probabilities. |
| `top_k` | integer; ≥0 | `0` | Sample only: 0 disables filtering; otherwise keep top k, capped by vocabulary size. |
| `top_p` | number; >0.0; ≤1.0 | `1.0` | Sample-only cumulative nucleus threshold (0,1]; 1 disables filtering; configurable. |
| `frequency_penalty` | number; ≥0.0 | `0.0` | Sample only: subtract penalty×occurrence count from each token logit; counts include valid prompt and generated tokens. |
| `num_return_sequences` | integer; >0 | `1` | Sequences per input; each return_index has an independently derived seed. |
| `emit_trace` | boolean | `false` | true emits trace for return_index=0 only, recording valid prompt IDs and logits before the first generated token. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

greedy requires temperature=1, top_k=0, top_p=1, frequency_penalty=0, num_return_sequences=1. sample applies frequency penalty, temperature, top-k, top-p, then CPU multinomial. Supported plans follow prompt/decode schedules.

### Source Locations

[src/mi/operators/generation/generate_text/operator.py](../../../src/mi/operators/generation/generate_text/operator.py); [src/mi/operators/generation/generate_text/params.py](../../../src/mi/operators/generation/generate_text/params.py); [src/mi/operators/generation/generate_text/spec.py](../../../src/mi/operators/generation/generate_text/spec.py).
