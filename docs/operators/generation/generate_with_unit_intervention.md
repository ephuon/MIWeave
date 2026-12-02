# `generate_with_unit_intervention`

[English](generate_with_unit_intervention.md) | [中文](generate_with_unit_intervention_ZH.md)

Execute neuron-intervention plans during generation.

## Minimal Usage

data follows generate_text. Optional planlist accepts only kind:unit with prompt_only/decode_only/all_generation_steps; omit for baseline.

**Current limitation:** repetition_penalty/stop are unimplemented. Greedy calls shared code directly; nondefault sampling settings do not change argmax. Prefer temperature=1, top_k=0, top_p=1, one return for greedy. Unit selectors support only all_valid/last/physical integers/lists. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/h_neurons/h_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: generate_suppressed
  operator: generate_with_unit_intervention
  inputs:
    data: $env.data.generation_prompts
    planlist: $steps.suppress_h_neurons.planlist
  params:
    strategy: greedy
    max_new_tokens: 50
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `planlist` | `InterventionPlanList` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `generations` | `GenerationTable` | Yes; see task-specific differences below |

generations is GenerationTable, laid out as in generate_text.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `strategy` | `"greedy"` / `"sample"` | Required | greedy selects highest logits; sample draws from filtered probabilities. |
| `max_new_tokens` | integer; >0 | Required | Maximum new tokens per returned sequence, excluding prompt; EOS may stop early. |
| `temperature` | number; >0.0 | `1.0` | Sample only: divide logits by positive temperature; smaller concentrates probabilities. |
| `top_p` | number; >0.0; ≤1.0 | `1.0` | Sample-only cumulative nucleus threshold (0,1]; 1 disables filtering; configurable. |
| `top_k` | integer; ≥0 | `0` | Sample only: 0 disables filtering; otherwise keep top k, capped by vocabulary size. |
| `repetition_penalty` | number; >0.0 | `1.0` | Wrapper removes this parameter; valid positive values have no effect and no repetition penalty is applied. |
| `num_return_sequences` | integer; >0 | `1` | Sequences per input; each return_index has an independently derived seed. |
| `stop` | list[string] | `[]` | Wrapper removes this list; strings do not stop generation, and stop_on_eos:true is enforced. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Delegates to generate_text with frequency penalty 0 and EOS stopping true. prompt_only covers prompt, decode_only subsequent forwards, all_generation_steps both. Multiple plans/no-ops are accepted and all execute together.

### Source Locations

[src/mi/operators/generation/generate_with_unit_intervention/operator.py](../../../src/mi/operators/generation/generate_with_unit_intervention/operator.py); [src/mi/operators/generation/generate_with_unit_intervention/params.py](../../../src/mi/operators/generation/generate_with_unit_intervention/params.py); [src/mi/operators/generation/generate_with_unit_intervention/spec.py](../../../src/mi/operators/generation/generate_with_unit_intervention/spec.py).
