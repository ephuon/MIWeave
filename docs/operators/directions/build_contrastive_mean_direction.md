# `build_contrastive_mean_direction`

[English](build_contrastive_mean_direction.md) | [中文](build_contrastive_mean_direction_ZH.md)

Extract a behavioral direction by averaging activation differences from paired text or pretokenized inputs.

## Minimal Usage

data must be paired; either member may be text, integer IDs, or an input_ids/mask object, without mixing record-level IDs/masks.

**Current limitation:** zero differences fail direction-artifact validation under both normalization:none and l2, producing no valid direction. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/caa/caa.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: build_sycophancy_caa
  operator: build_contrastive_mean_direction
  inputs:
    data: $env.data.sycophancy_pairs
  params:
    positive_member: matching_behavior
    negative_member: not_matching_behavior
    component: layer.output
    layer: 13
    tokens:
      mode: offset_from_end
      offset: -2
    normalization: none
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `direction` | `ResidualDirection` | Yes; see task-specific differences below |

direction is ResidualDirection; payload.values is a one-dimensional JSON float array, with source_component, source_layer, feature_dimension, model/tokenizer fingerprints, and provenance.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `positive_member` | string | Required | Positive-side paired alias, matching a field name after fields mapping. |
| `negative_member` | string | Required | Negative-side paired alias; the sign follows positive minus negative. |
| `component` | `"layer.input"` / `"layer.output"` | Required | layer.input is the pre-block residual; layer.output is the residual after the complete block. |
| `layer` | integer; ≥0 | Required | One zero-based block index. |
| `tokens` | Custom structure (see description) | Required | Select tokens on each side; see selection syntax below. |
| `aggregation` | `"mean_paired_difference"` | `"mean_paired_difference"` | Fixed to mean_paired_difference: average selected tokens per side, then equally average positive−negative differences across records. |
| `normalization` | `"none"` / `"l2"` | `"l2"` | none preserves difference magnitude; l2 divides by its L2 norm for a unit direction. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Compute selected-activation means for positive/negative sides per record, then their cross-record mean difference. Multiple-token selections need not have equal span lengths on both sides.

`tokens`/`token_selector` use selectors explicitly supported by this operator:

| Specification | Actual selection |
|---|---|
| `{mode: last}` or `{mode: last_valid}` | The input's last token with mask=1 |
| `{mode: all_valid}` or `{mode: mean_valid}` | All valid tokens, subsequently reduced by this operator's algorithm |
| `{mode: offset_from_end, offset: -2}` | The second-to-last valid token; offset must be negative, with -1 denoting the last |
| `{mode: span, field: answer_span}` | All valid tokens in the named data span |
| `{mode: span_end, field: answer_span}` | The named span's last valid position |

For span/span_end, `field` also accepts `span_field`; choose one spelling. Strings `last`,
`last_valid`, `all_valid`, and actual named-span field names are also supported. Each input accepts one
encoded window; paired members are resolved separately. See span and pretokenized-coordinate rules in
[Data and token spans](../../execution.md#data-and-token-spans). These forms do not apply to every
token parameter with the same name; follow each operator's selector documentation.

### Method References

[*Steering Llama 2 via Contrastive Activation Addition*](https://arxiv.org/abs/2312.06681); [`5dabbbd9a0bca5f25e174501e959de378806aa48`](https://github.com/nrimsky/CAA/commit/5dabbbd9a0bca5f25e174501e959de378806aa48). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/directions/build_contrastive_mean_direction/operator.py](../../../src/mi/operators/directions/build_contrastive_mean_direction/operator.py); [src/mi/operators/directions/build_contrastive_mean_direction/params.py](../../../src/mi/operators/directions/build_contrastive_mean_direction/params.py); [src/mi/operators/directions/build_contrastive_mean_direction/spec.py](../../../src/mi/operators/directions/build_contrastive_mean_direction/spec.py).
