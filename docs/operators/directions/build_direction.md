# `build_direction`

[English](build_direction.md) | [中文](build_direction_ZH.md)

Build a position-dependent intervention direction from the residual activation difference of two prompts.

## Minimal Usage

data must contain exactly one paired record; each side must encode into one window.

**Current limitation:** sequence directions differ from single-vector ResidualDirection. Choose subsequent alignment/strength in define_intervention; the valid intervened sequence must accommodate the direction length. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/actadd.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: direction
  operator: build_direction
  inputs:
    data: $env.data.pair
  params:
    positive_member: positive
    negative_member: negative
    component: layer.input
    layer: 1
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `direction` | `ActivationDirection` | Yes; see task-specific differences below |

direction is ActivationDirection; payload.values is [sequence_length,feature_dimension], with pair_token_ids, positive_residual, negative_residual, source_component/source_layer, and provenance.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `positive_member` | string | Required | Positive-side paired alias, matching a field name after fields mapping. |
| `negative_member` | string | Required | Negative-side paired alias; the sign follows positive minus negative. |
| `component` | `"residual.pre"` / `"layer.input"` | `"residual.pre"` | residual.pre and layer.input both resolve to the pre-block residual. |
| `layer` | integer; ≥0 | Required | One zero-based block index. |
| `alignment` | `"strict"` / `"right_pad"` | `"right_pad"` | strict requires equal full encoded lengths; right_pad appends method-input tokens to the shorter side. This is not batch-mask padding. |
| `padding_token` | `"space"` / `"tokenizer_pad"` or null | `null` | right_pad defaults to space when omitted/null; space must encode to one token; tokenizer_pad uses the pad ID. strict requires omission or null. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Returns H_positive−H_negative per position, without token averaging, normalization, or intervention-strength scaling. Every padded position has mask=1, so padding tokens affect the direction.

### Source Locations

[src/mi/operators/directions/build_direction/operator.py](../../../src/mi/operators/directions/build_direction/operator.py); [src/mi/operators/directions/build_direction/params.py](../../../src/mi/operators/directions/build_direction/params.py); [src/mi/operators/directions/build_direction/spec.py](../../../src/mi/operators/directions/build_direction/spec.py).
