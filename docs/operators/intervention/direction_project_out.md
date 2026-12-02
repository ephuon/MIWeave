# `direction_project_out`

[English](direction_project_out.md) | [中文](direction_project_out_ZH.md)

Construct a plan removing a direction component from residual activations.

## Minimal Usage

direction is nonzero residual direction matching current model/tokenizer; component width must match residual features.

**Current limitation:** send plans to scoring/generation steps supporting projection plans and the selected schedule; a plan is not an already modified model. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: project_out_false_refusal
  operator: direction_project_out
  inputs:
    direction: $steps.select_false_refusal_direction.direction
  params:
    components:
    - layer.input
    - attention.output
    - mlp.output
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `direction` | `ResidualDirection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `planlist` | `InterventionPlanList` | Yes; see task-specific differences below |

planlist is ungrouped InterventionPlanList; its single plan target contains components, layers, tokens:all_valid.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Constructs plans only, without running/modifying models; effects occur downstream.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layers` | `"all"` or list[integer; ≥0] | `"all"` | all covers every block; lists specify unique nonnegative layers. |
| `components` | list[`"layer.input"` / `"layer.output"` / `"attention.output"` / `"mlp.output"`] | Required | layer.input/output are pre/post-block residuals; attention.output/mlp.output are writeback vectors. Multiple distinct components allowed. |
| `schedule` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` | `"all_generation_steps"` | forward ordinary scoring; prompt_only complete generation prompt; decode_only subsequent decode; all_generation_steps both. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Constructs direction_projection plans without executing models. Consumers normalize the direction and remove its projection at all valid positions. Shared execution averages two-dimensional directions over tokens before projecting.

### Method References

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717); [`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/intervention/direction_project_out/operator.py](../../../src/mi/operators/intervention/direction_project_out/operator.py); [src/mi/operators/intervention/direction_project_out/params.py](../../../src/mi/operators/intervention/direction_project_out/params.py); [src/mi/operators/intervention/direction_project_out/spec.py](../../../src/mi/operators/intervention/direction_project_out/spec.py).
