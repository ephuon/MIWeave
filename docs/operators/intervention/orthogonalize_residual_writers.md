# `orthogonalize_residual_writers`

[English](orthogonalize_residual_writers.md) | [中文](orthogonalize_residual_writers_ZH.md)

Remove residual-writer weight components along a direction in a model copy.

## Minimal Usage

direction must be a nonzero same-model/tokenizer residual direction; adapter must expose the complete residual-writer inventory.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/refusal_direction/refusal_direction.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: orthogonalize_refusal_direction
  operator: orthogonalize_residual_writers
  inputs:
    direction: $steps.select_refusal_direction.direction
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `direction` | `ResidualDirection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `model` | `ModelHandle` | Yes; see task-specific differences below |

model is derived ModelHandle with modified writer names/output axes in provenance; base model remains unchanged.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Modifies weights or trains representation interventions on an independent copy, returning a derived `model` while retaining the base model. See persistence details below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

No operator parameters; omit `params` or use `{}`. Input artifact fields must still satisfy the constraints above.

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

No parameters. Removes direction projection along each cloned writer's residual-output axis using CPU float64, then converts back. Missing inventories or dimension mismatches fail without partially modifying only some writers.

### Method References

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717); [`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/intervention/orthogonalize_residual_writers/operator.py](../../../src/mi/operators/intervention/orthogonalize_residual_writers/operator.py); [src/mi/operators/shared/params.py](../../../src/mi/operators/shared/params.py); [src/mi/operators/intervention/orthogonalize_residual_writers/spec.py](../../../src/mi/operators/intervention/orthogonalize_residual_writers/spec.py).
