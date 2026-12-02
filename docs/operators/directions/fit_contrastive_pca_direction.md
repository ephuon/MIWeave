# `fit_contrastive_pca_direction`

[English](fit_contrastive_pca_direction.md) | [中文](fit_contrastive_pca_direction_ZH.md)

Perform PCA on paired-text activations to extract a contrastive direction.

## Minimal Usage

data uses paired positive/negative members; canonical aligns sides by record ID, with one window per side.

**Current limitation:** canonical {mode:mean_valid} and {mode:all_valid} both select all valid tokens and average each side. ibm_cast has separate input/numerical requirements; see compatibility mode below. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/conditional_activation_steering/conditional_activation_steering.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: fit_refusal_direction
  operator: fit_contrastive_pca_direction
  inputs:
    data: $env.data.refusal_pairs
  params:
    positive_member: refusal
    negative_member: comply
    component: layer.output
    layer: 15
    tokens:
      mode: last_valid
    method: pca_pairwise
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `diagnostics` | `DirectionFitTable` | Yes; see task-specific differences below |
| `direction` | `ResidualDirection` | Yes; see task-specific differences below |

direction is one-dimensional ResidualDirection; diagnostics always emits DirectionFitTable with sample_count, explained_variance_ratio, and singular_value; ibm_cast adds repository_fit evidence.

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
| `method` | `"pca_pairwise"` | Required | Fixed to pca_pairwise. |
| `numeric_mode` | `"canonical"` / `"ibm_cast"` | `"canonical"` | canonical uses float64 symmetric half-difference SVD; ibm_cast follows IBM CAST model precision, token reduction, and PCA order. They are not interchangeable automatically. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

canonical averages selected tokens per side, computes d_i=pos_i−neg_i, stacks [d_i/2;−d_i/2], and takes the first right singular vector. It flips sign if more pairs project higher on the negative side, not by enforcing a mean-difference dot-product sign.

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

ibm_cast additionally requires Transformers Llama, one unsharded process, default_batch_size:1, same-device float16/float32 parameters, layer.output excluding the final block, text members, special_tokens:tokenizer_default, padding:none, overflow:error. tokens accepts only last/last_valid/all_valid/mean_valid as strings or mode-only objects. This branch averages in model precision and uses compatible PCA; diagnostics retain raw activations and forward evidence.

### Source Locations

[src/mi/operators/directions/fit_contrastive_pca_direction/operator.py](../../../src/mi/operators/directions/fit_contrastive_pca_direction/operator.py); [src/mi/operators/directions/fit_contrastive_pca_direction/params.py](../../../src/mi/operators/directions/fit_contrastive_pca_direction/params.py); [src/mi/operators/directions/fit_contrastive_pca_direction/spec.py](../../../src/mi/operators/directions/fit_contrastive_pca_direction/spec.py).
