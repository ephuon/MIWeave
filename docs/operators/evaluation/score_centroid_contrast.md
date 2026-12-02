# `score_centroid_contrast`

[English](score_centroid_contrast.md) | [中文](score_centroid_contrast_ZH.md)

Classify text representations by similarity to two class centroids.

## Minimal Usage

centroids comes from same-model fit_contrastive_centroid_directions, with both centroids at the requested layer; data supplies scoring inputs and spans.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: latent_guard
  operator: score_centroid_contrast
  inputs:
    data: $env.data.latent_guard_test
    centroids: $steps.fit_harmfulness.centroids
  params:
    layer: 20
    component: layer.input
    span_field: instruction_span
    token_selector: span_end
    native_token_mean: true
    threshold: 0.0
    positive_label: harmful
    negative_label: harmless
    ground_truth_field: label
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `centroids` | `ContrastiveCentroidDirectionSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `scores` | `CentroidContrastTable` | Yes; see task-specific differences below |

scores is CentroidContrastTable with positive_cosine, negative_cosine, contrast, prediction, ground_truth.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layer` | integer; ≥0 | Required | Zero-based target layer, present in centroids.directions. |
| `component` | `"layer.input"` / `"layer.output"` | Required | layer.input is pre-block, layer.output post-block; match fitting coordinates. |
| `span_field` | string | Required | Default scoring span, also used by token_selector:span_end. |
| `token_selector` | Custom structure (see description) | Required | Required but nullable; null uses full span_field, span_end its last token; other selectors below. |
| `native_token_mean` | boolean | `false` | true averages tokens in capture precision; false converts to CPU float32 first. Match centroid fitting. |
| `threshold` | number | Required | Classification threshold for cos(vector,positive centroid)−cos(vector,negative centroid). |
| `positive_label` | string or integer or boolean | Required | Label emitted when contrast ≥ threshold. |
| `negative_label` | string or integer or boolean | Required | Label emitted when contrast < threshold. |
| `ground_truth_field` | string or null | `null` | Optional top-level ground-truth field, copied without accuracy computation. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Averages selected tokens per record, then computes both cosines and their difference in float64.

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

[src/mi/operators/evaluation/score_centroid_contrast/operator.py](../../../src/mi/operators/evaluation/score_centroid_contrast/operator.py); [src/mi/operators/evaluation/score_centroid_contrast/params.py](../../../src/mi/operators/evaluation/score_centroid_contrast/params.py); [src/mi/operators/evaluation/score_centroid_contrast/spec.py](../../../src/mi/operators/evaluation/score_centroid_contrast/spec.py).
