# `ablate_attention_projection_heads`

[English](ablate_attention_projection_heads.md) | [中文](ablate_attention_projection_heads_ZH.md)

Ablate selected attention-head projection weights in a model copy.

## Minimal Usage

heads is a nonempty distinct AttentionHeadSet with heads:[{layer:0,head:0}]; adapters must expose corresponding projection slices.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/safety_head_attribution/safety_head_attribution.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: ablate_query_heads
  operator: ablate_attention_projection_heads
  inputs:
    heads: $steps.select_sahara_heads.heads
  params:
    projections:
    - q
    mode: scale
    scale_factor: 1.0e-10
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `heads` | `AttentionHeadSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `model` | `ModelHandle` | Yes; see task-specific differences below |

model is a derived ModelHandle with attention_projection_ablation bundle/provenance; reference it explicitly through subsequent inputs.model. Default environment model is unchanged.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Modifies weights or trains representation interventions on an independent copy, returning a derived `model` while retaining the base model. See persistence details below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `projections` | list[`"q"` / `"k"` / `"v"` / `"o"`] | Required | q/k/v/o select query/key/value/output projections; unique combinations allowed. |
| `mode` | `"zero"` / `"scale"` / `"head_mean"` | `"zero"` | zero zeros slices; scale multiplies by scale_factor; head_mean replaces with the current cloned projection's mean across equal-width head blocks. |
| `scale_factor` | number | `0.0` | Used only for mode:scale; otherwise no weight effect. Finite negatives and 0 are allowed. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Clones the model and modifies adapter-listed slices, deduplicating overlapping/shared slices. head_mean uses current iterated parameters; multiple heads do not share a frozen original-head mean.

### Source Locations

[src/mi/operators/intervention/ablate_attention_projection_heads/operator.py](../../../src/mi/operators/intervention/ablate_attention_projection_heads/operator.py); [src/mi/operators/intervention/ablate_attention_projection_heads/params.py](../../../src/mi/operators/intervention/ablate_attention_projection_heads/params.py); [src/mi/operators/intervention/ablate_attention_projection_heads/spec.py](../../../src/mi/operators/intervention/ablate_attention_projection_heads/spec.py).
