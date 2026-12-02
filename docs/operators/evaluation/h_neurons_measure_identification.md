# `h_neurons.measure_identification`

[English](h_neurons_measure_identification.md) | [中文](h_neurons_measure_identification_ZH.md)

Identify fabrication-related neurons using the fixed H-Neurons protocol.

## Minimal Usage

Dedicated H-Neurons workflow. Each record contains input_ids, answer_span:[start,end), question_id, split, probe_class (hallucinated/faithful); both answer span and complement must be nonempty. protocol must match model and layer list.

**Current limitation:** arbitrary models exposing only public coordinates are unsupported. Protocol schema_version must be h-neurons-genuine-reduced-protocol/v1; training requires both classes. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backend: `transformers`. Real models must also satisfy data, coordinate, and capability requirements here; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/h_neurons/h_neurons_repository_variant.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: identify_h_neurons
  operator: h_neurons.measure_identification
  inputs:
    data: $env.data.records
    protocol: $env.assets.protocol
    model: $env.model
  params:
    model_source: meta-llama/Meta-Llama-3.1-8B-Instruct
    model_revision: 0e9e39f249a16976918f6564b8830bc894c89659
    expected_record_count: 20
    layers:
    - 0
    - 1
    - 2
    - 3
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `protocol` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `report` | `HNeuronIdentificationReport` | Yes; see task-specific differences below |

report is HNeuronIdentificationReport with features, training_rows, coefficients, intercept, selection (flat_index/layer/unit), predictions, and cleanup; not a directly consumable NeuronSelection.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Trains a probe/classifier without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `model_source` | string | Required | Model source string corresponding to protocol.model.source. |
| `model_revision` | string | Required | Actual model revision, matching protocol.model.revision. |
| `expected_record_count` | integer; >0 | Required | Required exact record count; IDs must be unique. |
| `layers` | `"all"` or list[integer; ≥0] | Required | Provide explicit layer indices matching protocol.layers exactly. Although all is declared valid, current code iterates and integer-converts it, so all cannot execute. |
| `epsilon` | number; >0.0 | `1e-08` | Positive CETT denominator smoothing: \|\|down_proj output\|\|₂+epsilon. |
| `regularization_c` | number; >0.0 | `1.0` | C for L1 liblinear logistic regression; smaller means stronger regularization. |
| `max_iterations` | integer; >0 | `1000` | Maximum logistic-regression iterations. |
| `random_state` | integer | `42` | Independent sklearn random seed, used directly rather than derived from runtime seed. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Requires model.model.layers with mlp.down_proj in every block. Captures projection input a and computes |a_j|×||W[:,j]||₂/(||output||₂+epsilon), averaging answer/complement separately. Concatenates selected layers to train an L1 probe and selects positive coefficients; test predicts answer representations only.

### Source Locations

[src/mi/operators/evaluation/h_neurons/operator.py](../../../src/mi/operators/evaluation/h_neurons/operator.py); [src/mi/operators/evaluation/h_neurons/params.py](../../../src/mi/operators/evaluation/h_neurons/params.py); [src/mi/operators/evaluation/h_neurons/spec.py](../../../src/mi/operators/evaluation/h_neurons/spec.py).
