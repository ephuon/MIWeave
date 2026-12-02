# `style_neurons.steer_decode`

[English](style_neurons_steer_decode.md) | [中文](style_neurons_steer_decode_ZH.md)

Zero selected style neurons and generate with contrastive decoding.

## Minimal Usage

selection comes from style_neurons.select_source_only, component mlp.nonlinearity_output, matching model fingerprint; data declares its group_dimension and contains only source_group records. Model needs KV cache and intermediate logits.

**Current limitation:** explicit candidate_layers:null in style_layers yields empty candidates and fails; omission uses last_four_before_final. Candidate numbers are early-exit depths: 0 embeddings, d block d−1. At least two candidates required. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/sneuron.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: steer
  operator: style_neurons.steer_decode
  inputs:
    data: $env.data.transfer
    selection: $steps.selection.selection
  params:
    contrast:
      mode: style_layers
      candidate_layers:
      - 0
      - 1
      relative_top: 0.1
    generation:
      max_new_tokens: 2
      decoding: greedy
      stop_on_eos: false
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `selection` | `Selection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `diagnostics` | `StyleNeuronDiagnostics` | No; see enabling conditions below |
| `generations` | `GenerationTable` | Yes; see task-specific differences below |

generations is GenerationTable with intervention_forward_count and premature_layer_counts; optional diagnostics is StyleNeuronDiagnostics.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `contrast` | `StyleContrastParams` object (see nested definitions) | `{"mode":"style_layers","candidate_layers":null,"relative_top":0.1}` | style_layers contrasts mature/early predictions of the zeroed model; reference_model contrasts zeroed and original models on the same sequence. Nested syntax below. |
| `generation` | `StyleGenerationParams` object (see nested definitions) or null | `null` | Prefer nested generation settings; cannot mix with any explicitly supplied top-level generation aliases, including null. |
| `max_new_tokens` | integer; >0 or null | `null` | Top-level alias; effectively 256 when omitted, equivalent to generation.max_new_tokens. |
| `decoding` | `"greedy"` / `"sample"` or null | `null` | Top-level alias; greedy/sample, effectively greedy when omitted. |
| `temperature` | number; >0.0 or null | `null` | Top-level alias; sample temperature, effectively 0.9 when omitted. |
| `top_k` | integer; ≥0 or null | `null` | Top-level alias; sample top-k filtering, 0 disables it. |
| `top_p` | number; >0.0; ≤1.0 or null | `null` | Top-level alias; configurable sample nucleus threshold, effectively 0.95 when omitted. |
| `repetition_penalty` | number; >0.0 or null | `null` | Top-level alias; effectively 1.2, applying to greedy/sample. Divide positive scores and multiply negative scores for previously seen tokens. |
| `stop_on_eos` | boolean or null | `null` | Top-level alias; effectively true when omitted. |
| `emit_diagnostics` | boolean | `false` | true supported only for contrast.mode:style_layers; emits per-step logits/jsd/APC/score sidecars. Enabling for reference_model fails. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `StyleContrastParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"style_layers"` / `"reference_model"` | `"style_layers"` | style_layers: zeroed-model mature/early contrast; reference_model: zeroed minus original model. |
| `candidate_layers` | `"last_four_before_final"` or list[integer; ≥0] or null | `null` | style_layers omission means last_four_before_final (depths max(0,L−4)…L−1); explicit arrays need ≥2 unique entries, explicit null fails as empty. reference_model forbids non-null values. |
| `relative_top` | number; ≥0.0; ≤1.0 | `0.1` | [0,1]; retains mature probabilities at least this fraction of the maximum; 0 disables it. |

#### `StyleGenerationParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `max_new_tokens` | integer; >0 | `256` | Maximum new tokens. |
| `decoding` | `"greedy"` / `"sample"` | `"greedy"` | greedy takes maximum penalized score; sample draws from filtered probabilities. |
| `temperature` | number; >0.0 | `0.9` | Positive sample-only temperature. |
| `top_k` | integer; ≥0 | `0` | Sample only: 0 disables top-k, otherwise retain the highest k. |
| `top_p` | number; >0.0; ≤1.0 | `0.95` | Configurable sample-only nucleus threshold (0,1]; 1 disables it. |
| `repetition_penalty` | number; >0.0 | `1.2` | Sign-dependent repetition penalty for seen tokens, active in greedy/sample; 1 disables it. |
| `stop_on_eos` | boolean | `true` | true stops at EOS; false continues to the length cap. |

### Execution Rules and Combination Constraints

Zeros selected neurons on every prompt/decode forward. style_layers selects maximum-JSD early depth per token; reference_model subtracts original final log probabilities from zeroed-model final log probabilities. Decodes after mature-probability relative_top filtering.

### Source Locations

[src/mi/operators/generation/style_neurons_steer_decode/operator.py](../../../src/mi/operators/generation/style_neurons_steer_decode/operator.py); [src/mi/operators/generation/style_neurons_steer_decode/params.py](../../../src/mi/operators/generation/style_neurons_steer_decode/params.py); [src/mi/operators/generation/style_neurons_steer_decode/spec.py](../../../src/mi/operators/generation/style_neurons_steer_decode/spec.py).
