# `fit_contrastive_centroid_directions`

[English](fit_contrastive_centroid_directions.md) | [中文](fit_contrastive_centroid_directions_ZH.md)

Extract layerwise centroids and mean-difference directions from designated regions of two text classes.

## Minimal Usage

data uses single inputs with a class field and named spans. Both classes need records; class_field reads record fields first, then same-named groups.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: fit_harmfulness
  operator: fit_contrastive_centroid_directions
  inputs:
    data: $env.data.harmfulness_fit
  params:
    class_field: class
    positive_value: harmful
    negative_value: harmless
    component: layer.input
    layers:
    - 16
    - 17
    - 18
    - 19
    - 20
    - 21
    - 22
    - 23
    span_field: instruction_span
    token_selector: span_end
    native_token_mean: true
    direction: positive_minus_negative
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `centroids` | `ContrastiveCentroidDirectionSet` | Yes; see task-specific differences below |

centroids is ContrastiveCentroidDirectionSet; payload.directions contains per-layer positive_centroid, negative_centroid, values, source_layer/layer, and provenance.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `class_field` | string | Required | Mapped class field name or declared group alias. |
| `positive_value` | string or integer or boolean | Required | Actual positive-class value, preserving string/integer/boolean type. |
| `negative_value` | string or integer or boolean | Required | Actual negative-class value; builds a separate centroid. |
| `component` | `"layer.input"` / `"layer.output"` | Required | layer.input is the pre-block residual; layer.output is the residual after the complete block. |
| `layers` | `"all"` or list[integer; ≥0] | Required | all or nonnegative layer indices; fits one direction per layer. |
| `span_field` | string | Required | Named span field used when token_selector is span_end or empty; object selectors may specify their own field. |
| `token_selector` | Custom structure (see description) | Required | span_end selects span_field's last token; null/empty uses its full span; see other selection forms below. |
| `native_token_mean` | boolean | `false` | true averages selected tokens in capture precision; false converts to CPU float32 first, affecting low-precision results. |
| `direction` | `"positive_minus_negative"` / `"negative_minus_positive"` | Required | positive_minus_negative returns positive centroid−negative centroid; negative_minus_positive reverses it. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Averages tokens per record, then equally averages records per class; returns both centroids and their difference per layer without automatic normalization.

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

### Source Locations

[src/mi/operators/directions/fit_contrastive_centroid_directions/operator.py](../../../src/mi/operators/directions/fit_contrastive_centroid_directions/operator.py); [src/mi/operators/directions/fit_contrastive_centroid_directions/params.py](../../../src/mi/operators/directions/fit_contrastive_centroid_directions/params.py); [src/mi/operators/directions/fit_contrastive_centroid_directions/spec.py](../../../src/mi/operators/directions/fit_contrastive_centroid_directions/spec.py).
