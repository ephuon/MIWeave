# `attribute_select_units`

[English](attribute_select_units.md) | [中文](attribute_select_units_ZH.md)

Attribute masked-target neurons and directly select units exceeding a relative threshold.

## Minimal Usage

Each data record contains input and target; input has exactly one model mask, and target encodes to exactly one token. Retain required groups.

**Current limitation:** selections are per record. The current define_intervention cannot consume the records layout directly. Users must explicitly define any aggregation rule. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/knowledge_neurons/knowledge_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: attribute
  operator: attribute_select_units
  inputs:
    data: $env.data.pararel_prompts
  params:
    baseline: zero
    steps: 20
    integration_rule: riemann_right
    threshold_ratio: 0.2
    emit_diagnostics: true
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `diagnostics` | `AttributionDiagnostics` | No; see enabling conditions below |
| `selection` | `Selection` | Yes; see task-specific differences below |

selection is a Selection; each payload.records entry contains record_id, group_values, and layers (layer → neuron-index array). diagnostics exists only when emit_diagnostics=true.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | `"mlp.post_activation"` | Fixed to mlp.post_activation; reads neuron vectors entering the MLP output projection. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all traverses every block; a list specifies zero-based block indices. |
| `token_selector` | `TokenSelectorParams` object (see nested definitions) or null | `null` | The current attribution implementation ignores this parameter and always uses the unique input mask position. It cannot change the attribution position. |
| `objective` | `"target_probability"` | `"target_probability"` | Fixed to target_probability: attribute the target token's softmax probability at the mask position. |
| `method` | `"integrated_gradients"` / `"activation"` | `"integrated_gradients"` | integrated_gradients integrates probability gradients along the straight path from zero to observed activations; activation returns raw signed mask-position activations. |
| `baseline` | `"zero"` or null | `null` | IG uses zero, also its effective default. Explicit specification, even null, is forbidden in activation mode. |
| `steps` | integer; ≥2 or null | `null` | IG integration-point count, effectively 20 when omitted; at least 2. Forbidden explicitly in activation mode. |
| `integration_batch_size` | integer; >0 or null | `null` | Integration points computed together; null uses steps. This is not the data batch size. Forbidden explicitly in activation mode. |
| `integration_rule` | `"riemann_right"` / `"riemann_left"` or null | `null` | riemann_right uses 1/S…1; riemann_left uses 0…(S-1)/S. IG defaults to riemann_right; forbidden explicitly in activation mode. |
| `emit_diagnostics` | boolean | `false` | true additionally emits diagnostics with tensor sidecars for complete attributions, baseline activations, and full-vocabulary target-position logits; false retains only sparse selections. |
| `threshold_ratio` | number; >0.0; ≤1.0 | Required | For each record, take the signed maximum M across all selected layers and retain units with score ≥ threshold_ratio × M; this is neither top-k nor per-layer normalization. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `TokenSelectorParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` or null | `null` | last selects the last valid token; span selects a named span; all_valid selects all valid tokens; null is resolved with other fields, subject to this page's support rules. This operator currently ignores the entire token_selector, so it has no positional effect. |
| `field` | string or null | `null` | Named span field for mode:span, which must be declared in data. This operator currently ignores the entire token_selector, so it has no positional effect. |
| `position` | `"last"` / `"all"` or null | `null` | last selects the last position in the range; all retains every position; see precedence rules here. This operator currently ignores the entire token_selector, so it has no positional effect. |
| `scope` | `"input"` / `"prefill"` / `"generated"` or null | `null` | Declares input/prefill/generated; the capture implementation described here does not switch phases accordingly. This operator currently ignores the entire token_selector, so it has no positional effect. |

### Execution Rules and Combination Constraints

Uses the same attribution algorithm as attribute_units, but selects each record's units by its cross-layer maximum in the same step without persisting a complete score table.

### Source Locations

[src/mi/operators/attribution/attribute_select_units/operator.py](../../../src/mi/operators/attribution/attribute_select_units/operator.py); [src/mi/operators/attribution/attribute_select_units/params.py](../../../src/mi/operators/attribution/attribute_select_units/params.py); [src/mi/operators/attribution/attribute_select_units/spec.py](../../../src/mi/operators/attribution/attribute_select_units/spec.py).
