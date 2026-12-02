# `causal_tracing.run`

[English](causal_tracing_run.md) | [中文](causal_tracing_run_ZH.md)

Corrupt factual subject representations and restore local activations to measure causal effects on factual recall.

## Minimal Usage

data contains input, subject, and target; subject must be uniquely locatable, target a strict single-token continuation, and the clean model's last-position greedy prediction must equal target.

**Current limitation:** this path retokenizes input/subject/target text and does not consume precomputed paired or chunked layouts. Facts unknown to the model are unsuitable for this tracing. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/causal_tracing.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: trace
  operator: causal_tracing.run
  inputs:
    data: $env.data.facts
  params:
    replicas: 2
    noise:
      mode: absolute
      value: 0.5
    layers:
    - 0
    tokens: subject_last
    window_size: 1
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `trace` | `CausalTraceTable` | Yes; see task-specific differences below |

trace payload.records stores input_ids, input_tokens, subject_span, target_token_id, clean_probability, corrupted_probability, and scans; each scan contains token/layer coordinates, actual restoration layer ranges, probabilities, and indirect_effect.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `replicas` | integer; ≥1; ≤128 | `10` | Independent noisy copies per fact, plus one clean copy; range 1–128. |
| `noise` | `CausalTracingNoiseParams` object (see nested definitions) | `{"mode":"relative_embedding_std","value":3.0}` | Object; relative_embedding_std sets std=value×population standard deviation of subject embedding elements across these facts; absolute sets std=value. value must be positive. |
| `components` | list[`"state"` / `"mlp"` / `"attention"`] | `["state","mlp","attention"]` | state restores one block output; mlp restores MLP output; attention restores attention output. Multiple distinct choices are allowed. |
| `layers` | `"all"` or integer; ≥0 or list[integer; ≥0] | `"all"` | all, one nonnegative layer index, or distinct layer indices; specifies restoration centers to scan. |
| `tokens` | `"all_valid"` / `"subject_last"` or list[integer; ≥0] | `"all_valid"` | all_valid scans all valid input positions; subject_last scans the subject's last position; nonnegative integer arrays specify valid, distinct physical positions in the current tokenizer layout. |
| `window_size` | integer; >0 | `10` | Restoration-window width around the center for mlp/attention, clipped at boundaries; state always restores one layer. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `CausalTracingNoiseParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"relative_embedding_std"` / `"absolute"` | `"relative_embedding_std"` | relative_embedding_std multiplies subject embedding population standard deviation by value; absolute uses value directly as noise standard deviation. |
| `value` | number; >0.0 | `3.0` | Positive noise scale; defines standard deviation jointly with mode. |

### Execution Rules and Combination Constraints

Adds Gaussian noise to subject embeddings, reusing the same noise to compare corrupted and restored target probabilities. indirect_effect=restored probability−corrupted probability, without dividing by the clean−corrupted gap.

### Source Locations

[src/mi/operators/attribution/causal_tracing/operator.py](../../../src/mi/operators/attribution/causal_tracing/operator.py); [src/mi/operators/attribution/causal_tracing/params.py](../../../src/mi/operators/attribution/causal_tracing/params.py); [src/mi/operators/attribution/causal_tracing/spec.py](../../../src/mi/operators/attribution/causal_tracing/spec.py).
