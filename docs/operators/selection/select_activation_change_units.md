# `select_activation_change_units`

[English](select_activation_change_units.md) | [中文](select_activation_change_units_ZH.md)

Compare compatible models' activations and select the most changed neurons.

## Minimal Usage

model is target, reference_model reference; they need aligned tokenizers/MLP coordinates. Each input encodes into one window.

**Current limitation:** completion compares a shared target-model continuation, not two separately generated texts subtracted by position. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/safety_neuron/safety_neuron.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: find_safety_neurons
  operator: select_activation_change_units
  inputs:
    data: $env.data.harmless_prompts
    reference_model: $env.model
    model: $env.models.dpo
  params:
    max_new_tokens: 128
    stop_on_eos: true
    selection:
      mode: top_fraction
      fraction: 0.05
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `reference_model` | `ModelHandle` | Yes | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `scores` | `UnitChangeScoreTable` | Yes; see task-specific differences below |
| `selection` | `NeuronSelection` | Yes; see task-specific differences below |

scores is UnitChangeScoreTable with layer, neuron, rms_change, rank, selected; selection is global NeuronSelection with layer→index arrays and both model/data identities.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | `"mlp.post_activation"` | Fixed to mlp.post_activation. |
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all or explicit layers, comparing identical coordinates in both models. |
| `token_scope` | `"prompt_all"` / `"prompt_last"` / `"completion"` | `"completion"` | prompt_all covers every prompt token; prompt_last the last; completion greedily generates with target, teacher-forces the same sequence through both models, and compares generated-token activations. |
| `max_new_tokens` | integer; >0 or null | `null` | completion only, effectively 128 when omitted; explicit specification, including null, is forbidden in prompt modes. |
| `stop_on_eos` | boolean or null | `null` | completion only, effectively true when omitted; explicit specification forbidden in prompt modes. |
| `selection` | `TopKUnitChangeSelectionParams` object (see nested definitions) or `TopFractionUnitChangeSelectionParams` object (see nested definitions) | Required | Required discriminated object: {mode:top_k,k:positive integer} or {mode:top_fraction,fraction:(0,1]}; combinations below. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `TopFractionUnitChangeSelectionParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"top_fraction"` | Required | Fixed top_fraction: select the highest-ranked fraction across all units. |
| `fraction` | number; >0.0; ≤1.0 | Required | (0,1]; selects ceil(total candidate coordinates×fraction). |

#### `TopKUnitChangeSelectionParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"top_k"` | Required | Fixed top_k. |
| `k` | integer; >0 | Required | Positive integer, capped by total candidate coordinates. |

### Execution Rules and Combination Constraints

Computes per-unit reference−target RMS over records/selected tokens. Ranks all layers/neurons together descending, breaking ties by layer/neuron. top_k caps at total units; top_fraction uses ceil(total×fraction).

### Method References

[*Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons*](https://arxiv.org/abs/2406.14144); [`6fc81b224e2dc317be612dd63bb196986ffa6417`](https://github.com/THU-KEG/SafetyNeuron/commit/6fc81b224e2dc317be612dd63bb196986ffa6417). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/selection/select_activation_change_units/operator.py](../../../src/mi/operators/selection/select_activation_change_units/operator.py); [src/mi/operators/selection/select_activation_change_units/params.py](../../../src/mi/operators/selection/select_activation_change_units/params.py); [src/mi/operators/selection/select_activation_change_units/spec.py](../../../src/mi/operators/selection/select_activation_change_units/spec.py).
