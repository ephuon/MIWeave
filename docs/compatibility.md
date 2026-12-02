# Versions and Compatibility

[English](compatibility.md) | [中文](compatibility_ZH.md)

The current configuration version is `mi.core/v1`, independent of the Python package version.
See the [configuration reference](core_ir.md) for fields and the [user guide](usage.md) for execution rules.

## Behavior of Existing Configurations

Core v1 rejects unknown configuration fields and operator parameters without silently changing data semantics or scientific variants.
Compatible updates may add optional fields or operators but do not change existing field defaults.
Relative path bases, model layer numbering, token coordinates, parameter semantics, port types, model modification,
and result provenance rules remain compatible. If upgrading requires configuration changes, follow that version's migration instructions.

Repeated runs can reuse compatible step caches; changes to implementation versions, resources, or configurations
may trigger recomputation. For retention of old results and their dependencies, see
[Results and cache](execution.md#results-and-cache).

Registering a parameter structure does not mean the current environment can execute the operator.
`static` checks configuration combinations; subsequent phases also check actual implementations, backends, and resources.
Pass cumulative `output` preflight checks before running; see [validation phases](execution.md#execution-and-validation).

## Legacy Parameter Names

The following legacy names remain accepted for existing Core v1 configurations. Prefer canonical names in new configurations;
most aliases may coexist with canonical names if their values agree, and conflicting values raise errors. For `capture_activations`,
`tokens` and `token_selector` are mutually exclusive even when their values match.

| Operator | Canonical name | Legacy alias |
|---|---|---|
| `capture_activations` | `tokens` | `token_selector` |
| `train_probe` | `controls` | `zero_input_control` |
| `compute_v_information` | `probability_offset` | `epsilon` |
| `generate_text` | `strategy` | `decoding` |
| `evaluate_generations` | `strip_whitespace` | `strip` |
| `define_intervention` | `action`, `schedule`, `alignment`, `factor` | `mode`, `scope`/`apply_during`, `position`, `value` |
| `rome.compute_update`, `memit.compute_updates` | Top-level optimization parameters | Nested `optimization` |
| `compute_activation_frequency` | `activation_threshold` | `condition: {op: gt, value: ...}` |
| `style_neurons.steer_decode` | Nested `generation` | Flat generation parameters |

Refer to each operator's parameter documentation for types, allowed combinations, and scientific meaning.
