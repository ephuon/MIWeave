# `define_intervention`

[English](define_intervention.md) | [中文](define_intervention_ZH.md)

Combine unit selections or directions with parameters into executable intervention plans.

## Minimal Usage

Provide exactly one of selection/direction. direction accepts ActivationDirection/ResidualDirection; selection currently handles only top-level layers or groups→layers, not records.

**Current limitation:** records from select_units/attribute_select_units are misread as layer dictionaries and fail at runtime, despite static Selection compatibility. Shared execution extracts all items.plan and applies them jointly without automatic group_value runs. Use separate steps and single-group plans for comparisons. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/knowledge_neurons/knowledge_neurons.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: suppress_plan
  operator: define_intervention
  inputs:
    selection: $steps.refine.selection
  params:
    component: mlp.post_activation
    action: zero
    tokens: prediction
    schedule: forward
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `direction` | `ActivationDirection` / `ResidualDirection` | No | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `selection` | `Selection` / `NeuronSelection` / `StyleNeuronSelection` | No | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `planlist` | `InterventionPlanList` | Yes; see task-specific differences below |

planlist.payload has group_dimension, items:[{group_value,plan}], planlist_fingerprint; unit target.layers maps layer-index strings to neuron-index lists.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Constructs plans only, without running/modifying models; effects occur downstream.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `mode` | `"add"` / `"zero"` / `"scale"` or null | `null` | Legacy action name; simultaneous values must agree. |
| `action` | `"add"` / `"zero"` / `"scale"` or null | `null` | add requires direction/strength; zero requires selection and zeros neurons; scale requires selection/factor. Choose explicitly. |
| `strength` | number or null | `null` | Finite add-only strength; 0 is no-op, negative reverses direction; forbidden for zero/scale. |
| `factor` | number; >0.0 or null | `null` | Positive scale-only factor; 0 is invalid, use action:zero instead. |
| `scope` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` or null | `null` | Schedule alias; must agree with schedule/apply_during when combined. |
| `position` | `"front"` / `"mid"` / `"back"` or null | `null` | Legacy alignment alias, not a token index. |
| `tokens` | Custom structure (see description) | `"all_valid"` | Token selection recorded in plans; direction/unit consumers differ, see forms below. Any parameter typing does not imply all values execute. |
| `component` | `"mlp.post_activation"` / `"mlp.nonlinearity_output"` or null | `null` | Selection component: mlp.post_activation or mlp.nonlinearity_output; inherits selection.component, then defaults to mlp.post_activation. Forbidden with direction; use target_component. |
| `value` | number or null | `null` | Legacy positive scale factor, agreeing with factor; add rejects value, use strength. |
| `apply_during` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` or null | `null` | Schedule alias, following scope rules. |
| `schedule` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` or null | `null` | forward means ordinary scoring; prompt_only generation prompt; decode_only subsequent decode; all_generation_steps both. Effective default is prompt_only for add and forward for zero/scale. |
| `alignment` | `"front"` / `"mid"` / `"back"` or null | `null` | Sequence-direction alignment only: front/start, mid/center, back/end of valid input; effectively front when omitted. Single-vector directions broadcast by tokens. |
| `target_layer` | integer; ≥0 or null | `null` | Direction-addition layer override, inheriting direction.source_layer. Forbidden for units, whose layers come from selection. |
| `target_component` | `"layer.input"` / `"layer.output"` / `"attention.output"` / `"mlp.output"` or null | `null` | Direction addition only: layer.input pre-block residual, layer.output post-block, attention.output/mlp.output sublayer outputs before writeback. Inherits source_component; currently ignored for units. |
| `group_values` | list[string or integer or boolean] or null | `null` | Constructs plans only for named groups in groups-layout selections; nonempty and no unknown groups. Forbidden for direction; currently does not filter selections without groups. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Constructs InterventionPlanList without running models. Missing schedule gets action-specific defaults. Zero-strength directions retain coordinates/direction with is_noop=true.

Direction prompt/forward tokens currently accepts null, all_valid, {mode:all_valid}, `{mode:from_span_start,field:steering_boundary}`, or `{mode:span,field:answer_span}` (span_field alias). from_span_start covers valid positions from span start onward. No last/integers/lists; declare a one-token named span for single positions.

Single-vector directions broadcast over resolved positions. Sequence directions ignore those positions and align their full length solely by alignment; tokens cannot crop them. Direction length must fit current valid tokens; KV-cache decode typically has one, so multi-token directions suit prompt_only.

Shared unit consumers accept all_valid, last, physical integer positions/lists, all valid. score_targets separately supports prediction; shared unit execution does not parse subject and similar forms.

Shared direction-addition decode resolves [0]: current token with KV cache, first token during uncached full-sequence recomputation. These paths are not equivalent for precise per-step positioning.

### Source Locations

[src/mi/operators/intervention/define_intervention/operator.py](../../../src/mi/operators/intervention/define_intervention/operator.py); [src/mi/operators/intervention/define_intervention/params.py](../../../src/mi/operators/intervention/define_intervention/params.py); [src/mi/operators/intervention/define_intervention/spec.py](../../../src/mi/operators/intervention/define_intervention/spec.py).
