---
name: miweave
description: >-
  Use MIWeave to reproduce a mechanistic interpretability paper, adapt a recipe to
  another model or dataset, design a missing operator, or diagnose an MIWeave YAML,
  validation error, runtime failure, or unexpected result.
---

# MIWeave

Reply in the user's language. Work in the mode that resolves the current obstacle.

| Intent | Open on demand |
| --- | --- |
| Reproduce a paper, write an experiment DAG, or adapt an existing recipe | [Reproduce](workflows/reproduce.md) |
| Design a missing primitive or contribute a new operator | [Design an operator](workflows/design-operator.md) |
| Fix an existing YAML, validation issue, runtime error, or surprising result | [Diagnose](workflows/diagnose.md) |

## Detect the environment

Run `python <skill-dir>/scripts/query_miweave.py env` with Python 3.11+.
`<skill-dir>` is the directory containing this file. Check `mi_importable` and
`operator_source`. Use the live registry for contracts. Source AST declarations
and bundled recipe metadata provide partial context when the live registry is
unavailable. Treat missing metadata as unverified and report any checks blocked
by an unavailable MIWeave installation.

Check the user's working project for a MIWeave source checkout with `pyproject.toml`,
`src/mi/`, and `reproduce/`. The helper reports whether **the skill itself** sits
in a checkout. A globally installed copy may report `in_miweave_repo: false`
while the working project is a checkout. Use that checkout's skill copy if you
need source fallback. In an external project use the bundled [recipe index](references/recipes-index.md),
[paradigms](references/paradigms.md), and [limitations](references/limitations-and-traps.md).
Design work in an external project ends with a Spec Card and checkout guidance.

## Shared invariants

- Use `schema_version: mi.core/v1`, explicit step IDs, and typed references such
  as `$env.data.<name>`, `$env.assets.<name>`, and `$steps.<id>.<port>`.
- Check the operator's `StrictParams`, required ports, multiplicity, payload
  shape, backend, `ModelOperation`, and `ParallelStrategy`. Confirm that an
  optional output is emitted in the selected execution path.
- Anchor local paths in YAML to the YAML directory. Shell preparation commands
  resolve their relative arguments from the working directory.
- Pin resources and scientific protocol. Declare component, layer, token or span
  coordinates with the actual runtime tokenizer. Keep `canonical` and
  `repository_variant` claims separate. Ask for unresolved choices instead of
  guessing values that change the method.
- For configs, run `mi inspect CONFIG.yaml --resolved`, then
  `mi validate CONFIG.yaml --phase static`, then
  `mi validate CONFIG.yaml --phase output` on prepared smoke resources.
  Run offline with `toy` when supported or a tiny dataset and a compatible local
  model. Use a distinct cache and output path for the smoke config. Report the
  completed checks and reserve paper-scale claims for paper-scale evidence.
- For authorized operator changes in a source checkout, require targeted
  unit/negative/cleanup tests, parity as applicable, documentation contracts,
  `pytest`, `ruff check .`, and `mypy src/mi`.

## Hand off between modes

- Fix an existing failure in `diagnose` before adapting the method in
  `reproduce`. Carry forward the verified config and the earliest failing phase.
- When Gap Analysis finds a capability gap, send `design-operator` the paper
  method and variant, DAG location, expected ports and payloads, and alternatives
  already checked. Resume `reproduce` once the required contract is available.
- If a new or adapted config fails any gate, send `diagnose` the config path,
  working directory, exact invocation and issue, backend, data sample, and
  expected behavior. Return to the originating mode after the fix is verified.
