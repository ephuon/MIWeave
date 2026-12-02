# `select_sparse_probe_units`

[English](select_sparse_probe_units.md) | [中文](select_sparse_probe_units_ZH.md)

Train an L1 sparse classification probe and select neurons by coefficients.

## Minimal Usage

features.rows needs record_id, layer, finite one-dimensional values; data supplies matching labels/splits. Layers need equal feature widths. Requires scikit-learn.

**Current limitation:** arbitrary concatenated/reduced feature indices are not original neurons; validation/test parameters are currently declarations only. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/h_neurons/h_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: identify_h_neurons
  operator: select_sparse_probe_units
  inputs:
    features: $steps.compute_cett.features
    data: $env.data.probe_records
  params:
    class_field: probe_class
    positive_values:
    - hallucinated_answer
    negative_values:
    - faithful_answer
    - faithful_other
    - hallucinated_other
    split_field: split
    penalty: l1
    coefficient_rule: positive
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `features` | `CETTFeatureTable` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `predictions` | `ProbePredictions` | Yes; see task-specific differences below |
| `probe` | `SparseUnitProbe` | Yes; see task-specific differences below |
| `selection` | `NeuronSelection` | Yes; see task-specific differences below |

probe is SparseUnitProbe with per-layer coefficients/intercept; predictions covers every qualifying row with probability/label/split; selection is global-layers mlp.post_activation NeuronSelection.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `class_field` | string | Required | Class field, read from records before groups. |
| `positive_values` | list[string or integer or boolean] | Required | Class values mapped to 1. |
| `negative_values` | list[string or integer or boolean] | Required | Class values mapped to 0; other classes are excluded. Avoid overlap with positive values. |
| `split_field` | string | Required | Split field; only train_values matches are fitted. |
| `train_values` | list[string or integer or boolean] | `["train"]` | Training split values; each layer needs both 0/1 classes. |
| `validation_values` | list[string or integer or boolean] | `["validation"]` | List currently ignored; no validation-based hyperparameter selection. |
| `test_values` | list[string or integer or boolean] | `["test"]` | List currently ignored; predictions cover all class-eligible feature rows. |
| `penalty` | `"l1"` | Required | Fixed l1: select units using sparse logistic-regression coefficients. |
| `regularization_c` | number; >0.0 | `1.0` | sklearn logistic-regression C; smaller means stronger regularization. |
| `solver` | `"liblinear"` / `"saga"` | `"liblinear"` | liblinear or saga, passed to sklearn LogisticRegression. |
| `max_iterations` | integer; >0 | `1000` | Maximum sklearn fitting iterations. |
| `coefficient_rule` | `"nonzero"` / `"positive"` | Required | nonzero retains all nonzero coefficients; positive only strictly positive ones. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Fits binary L1 logistic regression per layer without validation/test hyperparameter selection. Each feature dimension is treated as the same-index neuron, so inputs must already have that meaning.

### Source Locations

[src/mi/operators/probing/select_sparse_probe_units/operator.py](../../../src/mi/operators/probing/select_sparse_probe_units/operator.py); [src/mi/operators/probing/select_sparse_probe_units/params.py](../../../src/mi/operators/probing/select_sparse_probe_units/params.py); [src/mi/operators/probing/select_sparse_probe_units/spec.py](../../../src/mi/operators/probing/select_sparse_probe_units/spec.py).
