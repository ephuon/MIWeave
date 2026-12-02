# `train_probe`

[English](train_probe.md) | [中文](train_probe_ZH.md)

Train classification probes on activations, optionally with zero-input controls.

## Minimal Usage

Every task/component/layer/token_slot coordinate must cover all task records with consistent token_id/text/annotations. Optional same-ID data supplies labels/splits.

**Current limitation:** differing token texts are not automatically comparable slots; explicit validation/test sets are not reported separately. Language-model parameters are unchanged. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../examples/quickstart/experiment.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: probe
  operator: train_probe
  inputs:
    activations: $steps.capture.activations
  params:
    group_by: task_id
    learning_rate: 0.05
    epochs: 100
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `activations` | `ActivationSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `data` | `DatasetView` | No | `$env.data.<name>`; see record fields and spans above. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `predictions` | `ProbePredictions` | Yes; see task-specific differences below |
| `probes` | `ProbeSet` | No; see enabling conditions below |

probes is ProbeSet with coordinates, variant, classes, weights, bias; predictions is ProbePredictions with variant, true_label, predicted_label, probabilities, true_label_log_probability.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `probe` | `"linear"` | `"linear"` | Fixed linear: linear classifier with bias. |
| `loss_input` | `"logits"` / `"probabilities"` | `"logits"` | logits uses standard logit cross-entropy; probabilities feeds softmax probabilities into CrossEntropyLoss for compatibility, differing from standard cross-entropy. |
| `group_by` | string or null | `null` | Fits independent tasks by this group_values key; null pools into one task. |
| `label_field` | string | `"label"` | Label field in data; without data, only label is accepted and read from activations. |
| `batch_size` | integer; >0 or null | `null` | torch_adam batch size; null uses runtime default. |
| `learning_rate` | number; >0.0 | `0.0001` | torch_adam learning rate only. |
| `weight_decay` | number; ≥0.0 | `0.0` | Nonnegative torch_adam weight decay only. |
| `epochs` | integer; >0 | `15` | Full training-set epochs for torch_adam only. |
| `optimizer` | `"adam"` | `"adam"` | Fixed adam; unused by sklearn. |
| `train_fraction` | number; >0.0; <1.0 | `0.8` | Class-stratified training ratio (0,1) without split_field; at least two records per class to retain train/test. |
| `split_field` | string or null | `null` | Explicit splits require optional data input; without value lists, only train/test is accepted. |
| `train_values` | list[string or integer or boolean] or null | `null` | Explicit training values; provide nonempty, mutually disjoint validation_values/test_values together. |
| `validation_values` | list[string or integer or boolean] or null | `null` | Currently pooled with test_values for evaluation, without independent validation selection. |
| `test_values` | list[string or integer or boolean] or null | `null` | Explicit evaluation values; pooled with validation_values in outputs. |
| `solver` | `"torch_adam"` / `"liblinear"` / `"lbfgs"` | `"torch_adam"` | torch_adam uses PyTorch Adam; liblinear/lbfgs uses scikit-learn logistic regression. |
| `max_iterations` | integer; >0 | `1000` | sklearn maximum iterations only. |
| `regularization_c` | number; >0.0 | `1.0` | sklearn C only; smaller means stronger regularization. |
| `zero_input_control` | boolean or null | `null` | Explicit zero-input control switch; null defers to controls. |
| `controls` | list[`"zero_input"`] or null | `["zero_input"]` | Default [zero_input] trains an additional all-zero-feature model; []/null disables it. Must agree with explicit zero_input_control. |

## Advanced Usage (Usually Not Needed)

### Training Rules

Trains conditional and optional zero-input models separately per task/component/layer/slot, emitting predictions only for evaluation records. Random splits are label-stratified and step/task-seeded; coordinates within a task share splits.

### Source Locations

[src/mi/operators/probing/train_probe/operator.py](../../../src/mi/operators/probing/train_probe/operator.py); [src/mi/operators/probing/train_probe/params.py](../../../src/mi/operators/probing/train_probe/params.py); [src/mi/operators/probing/train_probe/spec.py](../../../src/mi/operators/probing/train_probe/spec.py).
