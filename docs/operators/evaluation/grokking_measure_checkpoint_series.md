# `grokking.measure_checkpoint_series`

[English](grokking_measure_checkpoint_series.md) | [中文](grokking_measure_checkpoint_series_ZH.md)

Measure checkpoint performance and Fourier learning progress for modular addition models.

## Minimal Usage

data contains integer operands, target, and two splits; checkpoints is {checkpoints:[{step,path or source,checksum}]}; fourier_basis is an orthogonal [modulus,modulus] matrix/values.

**Current limitation:** restricted and trig are currently identical; fourier_neuron_energy is not neuron-representation energy. These parameter names do not establish complete original-paper representation analysis. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/grokking_progress_measures/grokking_progress_measures.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: measure_grokking
  operator: grokking.measure_checkpoint_series
  inputs:
    data: $env.data.modular_addition
    checkpoints: $env.assets.mainline_checkpoints
    fourier_basis: $env.assets.mod113_fourier_basis
  params:
    operation: modular_addition
    modulus: 113
    input_fields:
    - a
    - b
    target_field: c
    split_group: split
    train_value: train
    test_value: test
    key_frequencies:
    - 14
    - 35
    - 41
    - 42
    - 52
    measures:
    - loss
    - accuracy
    - weight_l2
    - restricted_loss
    - restricted_accuracy
    - excluded_loss
    - excluded_accuracy
    - trig_loss
    - trig_accuracy
    - fourier_embedding_norm
    - fourier_neuron_energy
    - logit_frequency_coefficient
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `checkpoints` | `CheckpointSeriesManifest` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `fourier_basis` | `Asset` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `measures` | `ProgressMeasureTable` | Yes; see task-specific differences below |

measures is ProgressMeasureTable with checkpoint_step, checkpoint_checksum, measure, split, value rows.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Temporarily loads checkpoints into the current model; restores original weights, gradients, and training state on success or failure.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `operation` | string | Required | Only modular_addition currently executes; other strings fail at runtime. |
| `modulus` | integer; >0 | Required | Positive modulus/output-class count; operands/targets must lie in [0,modulus). |
| `input_fields` | list[string] | Required | Operand field names in model input-token order; used directly as token IDs without text tokenization. |
| `target_field` | string | Required | Integer target field. |
| `split_group` | string | Required | Train/test split field or group alias. |
| `train_value` | string or integer or boolean | Required | Actual training split value, with records present. |
| `test_value` | string or integer or boolean | Required | Actual test split value, with records present and distinct from training. |
| `key_frequencies` | list[integer; ≥0] | Required | Unique ascending frequencies in 1…floor((modulus−1)/2), corresponding to Fourier cos/sin column pairs. |
| `measures` | list[string] | Required | Supports loss/accuracy, restricted_/trig_/excluded_ variants, weight_l2, logit_frequency_coefficient, fourier_embedding_norm, and fourier_neuron_energy; definitions below. |
| `embedding_component` | Custom structure (see description) | `{"component":"token_embedding.weight"}` | Selector currently ignored; reads weights from the model's public embedding interface automatically. |
| `mlp_component` | Custom structure (see description) | `{"component":"mlp.post_activation","layer":0}` | Currently ignored; fourier_neuron_energy measures logits' Fourier-coefficient energy without capturing MLP. |
| `unembedding_component` | Custom structure (see description) | `{"component":"unembedding.weight"}` | Currently ignored; the named unembedding is not read separately. |
| `compute_dtype` | `"float32"` / `"float64"` | `"float64"` | Accepts float32/float64 declarations, but Fourier computation is fixed to CPU float64 after converting logits to float32. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Validates strictly increasing checkpoint steps, file SHA256, and strict state_dict loading. Each checkpoint computes split metrics from the last position's first modulus logits; restores state_dict, gradients, and training state on success/failure.

Checkpoint paths resolve relative to configuration; checksum is SHA256 with optional sha256: prefix. Supports npz or torch weights_only state_dict/model_state_dict.

Let P project orthogonally onto the Fourier constant and selected frequency columns: ordinary loss/accuracy uses logits; restricted_/trig_ uses logits@P; excluded_ uses logits−logits@P. weight_l2 is all-parameter L2 norm; logit_frequency_coefficient is mean absolute selected coefficient; fourier_embedding_norm is selected embedding-coefficient L2 norm; fourier_neuron_energy is currently mean squared selected **logit** coefficients.

### Source Locations

[src/mi/operators/evaluation/grokking/operator.py](../../../src/mi/operators/evaluation/grokking/operator.py); [src/mi/operators/evaluation/grokking/params.py](../../../src/mi/operators/evaluation/grokking/params.py); [src/mi/operators/evaluation/grokking/spec.py](../../../src/mi/operators/evaluation/grokking/spec.py).
