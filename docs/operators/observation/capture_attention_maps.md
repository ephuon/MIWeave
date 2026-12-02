# `capture_attention_maps`

[English](capture_attention_maps.md) | [中文](capture_attention_maps_ZH.md)

Capture attention logits or probabilities at specified layers.

## Minimal Usage

data has ordinary input, one window each; adapter must support requested attention coordinates.

**Current limitation:** max-reduced probability rows generally no longer sum to 1 and cannot directly feed normalized-probability scoring. Transformers model loading does not imply post-RoPE-logit capture support. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/massive_activations/massive_activations.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: capture_layer3_attention_logits
  operator: capture_attention_maps
  inputs:
    data: $env.data.mmlu_prompt
  params:
    layers:
    - 2
    quantity: logits
    head_reduction: mean
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `maps` | `AttentionMapSet` | Yes; see task-specific differences below |

maps is AttentionMapSet with record_id, layer, quantity, values, groups; logits include valid_mask, probabilities source_dtype; payload.head_reduction records reduction.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layers` | list[integer; ≥0] | Required | Nonempty distinct nonnegative layer indices; not literal all. |
| `quantity` | `"logits"` / `"probabilities"` | Required | logits captures pre-softmax scores with valid_mask; probabilities captures post-softmax attention and preserves source_dtype. |
| `head_reduction` | `"none"` / `"mean"` / `"max"` | `"none"` | none retains [head,query,key]; mean/max reduce heads to [query,key]. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Real models capture through adapters; toy simulates attention from scaled layer.input dot products for workflow checks. Invalid logits serialize as null, not JSON Infinity.

### Source Locations

[src/mi/operators/observation/capture_attention_maps/operator.py](../../../src/mi/operators/observation/capture_attention_maps/operator.py); [src/mi/operators/observation/capture_attention_maps/params.py](../../../src/mi/operators/observation/capture_attention_maps/params.py); [src/mi/operators/observation/capture_attention_maps/spec.py](../../../src/mi/operators/observation/capture_attention_maps/spec.py).
