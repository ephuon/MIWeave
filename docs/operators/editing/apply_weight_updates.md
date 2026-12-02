# `apply_weight_updates`

[English](apply_weight_updates.md) | [中文](apply_weight_updates_ZH.md)

Apply weight deltas to an independent model copy, producing an edited model.

## Minimal Usage

updates is WeightUpdateSet; base_model/base_model_fingerprint must match input model. Accepts updates/items arrays with parameter, delta, and optional shape.

**Current limitation:** delta may be numeric arrays or tensor sidecars, whose files must be retained. The same base-fingerprinted update cannot be reapplied to an already edited model. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/memit.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: apply
  operator: apply_weight_updates
  inputs:
    updates: $steps.updates.updates
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `updates` | `WeightUpdateSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `model` | `ModelHandle` | Yes; see task-specific differences below |

model is a new ModelHandle, passed to scoring/generation via $steps.<id>.model; this output is not cached.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Modifies weights or trains representation interventions on an independent copy, returning a derived `model` while retaining the base model. See persistence details below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

No operator parameters; omit `params` or use `{}`. Input artifact fields must still satisfy the constraints above.

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

No operator parameters. Deep-copies the base model, validates all coordinates and delta shapes/finiteness, then adds every delta. Public coordinates convert to backend storage layout; legacy string names already use storage layout.

### Source Locations

[src/mi/operators/editing/apply_weight_updates/operator.py](../../../src/mi/operators/editing/apply_weight_updates/operator.py); [src/mi/operators/shared/params.py](../../../src/mi/operators/shared/params.py); [src/mi/operators/editing/apply_weight_updates/spec.py](../../../src/mi/operators/editing/apply_weight_updates/spec.py).
