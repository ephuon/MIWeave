# `capture_activations`

[English](capture_activations.md) | [中文](capture_activations_ZH.md)

Capture model activations at specified components, layers, and token positions.

## Minimal Usage

Ordinary data needs input; paired data needs input_member. Retain probe labels or supply label data separately to train_probe.

**Current limitation:** scope accepts input/prefill/generated but capture ignores it, always forwarding the supplied complete input. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../examples/quickstart/experiment.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: capture
  operator: capture_activations
  inputs:
    data: $env.data.prompts
  params:
    components:
    - layer.output
    layers:
    - 0
    tokens:
      position: last
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `activations` | `ActivationSet` | Yes; see task-specific differences below |
| `diagnostics` | `ActivationDiagnostics` | No; see enabling conditions below |

activations.payload.rows orders records/components/layers/tokens with record_id, component, layer, token_index, token_slot, token_id, token_text, values/vector, label, group_values/groups, annotations. token_slot is last for last selection, otherwise zero-based.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `components` | list[`"embedding.output"` / `"layer.input"` / `"mlp.input"` / `"attention.output"` / `"mlp.nonlinearity_output"` / `"mlp.post_activation"` / `"mlp.output"` / `"layer.output"`] | Required | Public components: embedding.output word embeddings; layer.input/output pre/post-block; mlp.input actual MLP input; attention.output/mlp.output before residual writeback; mlp.nonlinearity_output after nonlinearity before gating; mlp.post_activation output-projection input. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all or distinct nonnegative layers; embedding.output is independent of block indices and captured once. |
| `tokens` | `TokenSelectorParams` object (see nested definitions) or null | `null` | null/empty selector effectively means last; other forms below. |
| `token_selector` | `TokenSelectorParams` object (see nested definitions) or null | `null` | Alias for tokens; mutually exclusive even when values match. |
| `token_annotations` | list[string] | `[]` | Source list fields copied into activation rows; list lengths must match final selected token counts, with scalar/null elements only. |
| `input_member` | string or null | `null` | Paired member alias; usually omitted for single inputs. |
| `label_value` | string or integer or boolean or null | `null` | Non-null overrides every output label; omission copies data label. |
| `emit_diagnostics` | boolean | `false` | true also emits row_index and float32 activation-matrix sidecars; false only ActivationSet. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `TokenSelectorParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` or null | `null` | last selects last valid token; span a named span; all_valid all valid tokens; null resolves with other fields per this page's support rules. |
| `field` | string or null | `null` | Named span field for mode:span, declared in data. |
| `position` | `"last"` / `"all"` or null | `null` | last takes the range's last position; all retains every position; precedence below. |
| `scope` | `"input"` / `"prefill"` / `"generated"` or null | `null` | Declares input/prefill/generated; capture here does not switch phases accordingly. |

### Execution Rules and Combination Constraints

One read-only forward per record captures all components/layers. Converts vectors to float32; cleans hooks on success/failure.

TokenSelectorParams: `{mode: last}`/`{position: last}` selects last valid token; `{mode: all_valid}`/`{position: all}` all valid tokens; `{mode: span, field: answer_span, position: all}` named span, with position:last selecting its end. Span position defaults to all. field is allowed only with mode:span and must exist. Avoid conflicting mode/position; precedence is span → all_valid/position:all → last.

### Method References

[*Exploring Concept Depth: How Large Language Models Acquire Knowledge and Concept at Different Layers?*](https://aclanthology.org/2025.coling-main.37/); [`4902d58365f7cdc603cfe71c0b627dfbcd1a1125`](https://github.com/Luckfort/CD/commit/4902d58365f7cdc603cfe71c0b627dfbcd1a1125). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/observation/capture_activations/operator.py](../../../src/mi/operators/observation/capture_activations/operator.py); [src/mi/operators/observation/capture_activations/params.py](../../../src/mi/operators/observation/capture_activations/params.py); [src/mi/operators/observation/capture_activations/spec.py](../../../src/mi/operators/observation/capture_activations/spec.py).
