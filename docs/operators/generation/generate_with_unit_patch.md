# `generate_with_unit_patch`

[English](generate_with_unit_patch.md) | [中文](generate_with_unit_patch_ZH.md)

Replace selected target-model units with live guide-model neuron values during generation.

## Minimal Usage

model is the generation target; guide_model supplies live activations. selection must come from select_activation_change_units with selection-time model=this guide_model and reference_model=this target, passing fingerprint checks.

**Current limitation:** requires nonempty global NeuronSelection, scores_fingerprint/selection_fingerprint, and complete provenance. Ordinary select_units records selections are unsupported. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/safety_neuron/safety_neuron.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: patch_sft_with_dpo_safety_units
  operator: generate_with_unit_patch
  inputs:
    data: $env.data.red_team_prompts
    selection: $steps.find_safety_neurons.selection
    guide_model: $env.models.dpo
    model: $env.model
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `guide_model` | `ModelHandle` | Yes | Omit for the default model, or reference a named/previously derived model. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `selection` | `NeuronSelection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `generations` | `GenerationTable` | Yes; see task-specific differences below |

generations is GenerationTable with both model identities, selection/decoding fingerprints, and standard rows.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | `"mlp.post_activation"` | Fixed mlp.post_activation, matching selection.component. |
| `source` | `"live_guide_model"` | `"live_guide_model"` | Fixed live_guide_model; not a precomputed activation cache. |
| `schedule` | `"prefill_and_decode"` | `"prefill_and_decode"` | Fixed prefill_and_decode; replaces on every generation forward. |
| `strategy` | `"greedy"` | `"greedy"` | Fixed greedy. |
| `max_new_tokens` | integer; >0 | `128` | Maximum new tokens per returned sequence, excluding prompt; EOS may stop early. |
| `max_total_tokens` | integer; >0 or null | `null` | Optional total valid prompt+generation cap, greater than each prompt length. |
| `stop_on_eos` | boolean | `true` | true requires an EOS ID and stops there; false continues to the length cap. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Each step forwards both models over the same complete prompt+generated IDs, copies all-position activations at selected guide layers/neurons into the target, then greedily chooses the next token. Recomputes the full sequence without KV-cache reuse.

### Method References

[`6fc81b224e2dc317be612dd63bb196986ffa6417`](https://github.com/THU-KEG/SafetyNeuron/commit/6fc81b224e2dc317be612dd63bb196986ffa6417). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/generation/generate_with_unit_patch/operator.py](../../../src/mi/operators/generation/generate_with_unit_patch/operator.py); [src/mi/operators/generation/generate_with_unit_patch/params.py](../../../src/mi/operators/generation/generate_with_unit_patch/params.py); [src/mi/operators/generation/generate_with_unit_patch/spec.py](../../../src/mi/operators/generation/generate_with_unit_patch/spec.py).
