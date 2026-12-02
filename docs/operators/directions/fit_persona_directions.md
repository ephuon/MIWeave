# `fit_persona_directions`

[English](fit_persona_directions.md) | [中文](fit_persona_directions_ZH.md)

Compare regional activations of paired persona responses to extract multilayer persona directions.

## Minimal Usage

data must be paired with separate response spans. Group declarations do not filter records; include only intended fitting records in this source.

**Current limitation:** to fit only eligible=true or a particular trait, explicitly create that data file first; groups alone do not filter inputs. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/persona_vectors/persona_vectors.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: fit_evil_directions
  operator: fit_persona_directions
  inputs:
    data: $env.data.extraction_pairs
  params:
    positive_member: positive
    negative_member: negative
    positive_response_span_field: positive_response_span
    negative_response_span_field: negative_response_span
    component: layer.output
    layers:
    - 15
    - 16
    - 17
    - 18
    - 19
    - 20
    - 21
    - 22
    normalization: none
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `directions` | `ResidualDirectionSet` | Yes; see task-specific differences below |

directions is ResidualDirectionSet; payload.directions contains per-layer ResidualDirection with values, source_layer, and compatibility layer fields.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `positive_member` | string | Required | Positive-side paired alias, matching a field name after fields mapping. |
| `negative_member` | string | Required | Negative-side paired alias; the sign follows positive minus negative. |
| `positive_response_span_field` | string | Required | Named token-span field for positive responses. |
| `negative_response_span_field` | string | Required | Named token-span field for negative responses, which may differ from the positive side. |
| `component` | `"layer.output"` | Required | Fixed to layer.output: residual after the complete block. |
| `layers` | `"all"` or list[integer; ≥0] | Required | all or nonnegative layer indices; produces one direction per layer. |
| `token_reduction` | `"mean_span"` | `"mean_span"` | Fixed mean_span: equally average tokens within each response span. |
| `record_reduction` | `"difference_of_means"` | `"difference_of_means"` | Fixed difference_of_means: positive-record mean minus negative-record mean, with equal record weights. |
| `normalization` | `"none"` / `"l2"` | `"l2"` | none preserves difference magnitude; l2 divides by its L2 norm for a unit direction. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Computes positive/negative response mean differences per layer, optionally L2-normalized. It neither fits separately by trait/eligible nor filters automatically.

### Source Locations

[src/mi/operators/directions/fit_persona_directions/operator.py](../../../src/mi/operators/directions/fit_persona_directions/operator.py); [src/mi/operators/directions/fit_persona_directions/params.py](../../../src/mi/operators/directions/fit_persona_directions/params.py); [src/mi/operators/directions/fit_persona_directions/spec.py](../../../src/mi/operators/directions/fit_persona_directions/spec.py).
