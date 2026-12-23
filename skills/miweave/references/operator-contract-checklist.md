# Operator contract checklist

Use this checklist for an authorized contribution in a MIWeave source checkout.
The project contracts are in `CONTRIBUTING.md`, `src/mi/operators/registry.py`,
`src/mi/operators/builtin.py`, and `tests/contract/test_user_documentation.py`.
For design and portability, see the [operator design workflow](../workflows/design-operator.md).

## Identity, schema, and registration

- [ ] Define a single, stable YAML name and category. Use
  `src/mi/operators/<category>/<operator>/{__init__.py,params.py,spec.py,operator.py}`.
  Put reusable foundations in `operators/shared/`. Preserve the compatibility
  exports in `mi.operators.paper` and `mi.operators.params` where applicable.
- [ ] Use `StrictParams` for parameter and nested-object contracts. Specify types,
  defaults, required fields, aliases, mutually exclusive combinations, and constraints.
  The shared `StrictParams` class lives in `mi.operators.shared.params` and is
  re-exported from `mi.operators.params`. Reject unknown keys. Check omitted
  versus explicit `null` behavior. Derive
  `allowed_params` and `required_params` from the actual parameter model.
- [ ] Declare every input and output as a `PortDefinition` with type, requiredness,
  multiplicity (`accepts_many`), and any `accepted_types`. State when optional
  outputs are produced. Check payload layout, model identity, and provenance in
  addition to declared port type. Reuse typed artifacts where their contracts fit.
- [ ] Declare supported backends, required `ModelOperation` values, and whether
  multiple model handles are allowed. Validate capability and model differences
  before state changes. Bind exact layer, token, component, and unit/head semantics.
- [ ] Define `build_definition`, `IMPLEMENTATION`, and `IMPLEMENTATION_VERSION`
  in `spec.py`. Register the definition factory in `registry.py`. Add the callable
  and version to `IMPLEMENTATIONS` and `IMPLEMENTATION_VERSIONS` in `builtin.py`.
  Verify both schema lookup and installed implementation via the live registry.
- [ ] Record design and compatibility decisions. Protect existing defaults,
  paths, coordinates, output schemas, behavior, cache keys, and public exports.
  Change the implementation version when behavior or cache identity changes.
  Incompatible behavior needs a new Core or artifact schema version and a migration
  path. Complete compatibility analysis before removing a parameter alias.

## Model state, memory, and parallelism

- [ ] Inventory forwards, generation stages, hooks, model copies, gradients,
  writable tensors, and derived state. Define who owns each resource. Clean up
  hooks and temporary state in `finally` or a context manager on success and
  exception. Verify model identity, restoration of weights/mode, and independent
  derived handles where applicable.
- [ ] Calculate peak memory and persisted artifact size. Bound token/layer grids
  and retained tensors. Preserve full model/data/target identity during shared
  circuit or projection lifecycles. Preflight every required residual writer and
  alias before attempting weight updates.
- [ ] Choose `ParallelStrategy` with actual partition and merge semantics. Use
  `record_map` for independent records, `gather_then_finalize` for global work on
  gathered records, or `associative_reduce` when the merge is associative. Use
  `rank0_only` for single-rank work, `replicated_state_change` for consistent
  updates across replicas, and `custom_synchronized` for explicit synchronization.
  Document restrictions if the strategy is `None`. Version changes to parallel
  behavior with the relevant `parallel_version` and verify identity and ordering.

## Tests, documentation, and verification

- [ ] Add positive tests for numerical and payload semantics, and negative tests
  for unknown parameters, unavailable ports, invalid coordinates/capabilities,
  and incompatible payloads as applicable. Exercise both success and injected
  failure to check state and hook cleanup. Keep historical fixtures intact.
- [ ] Add parity tests where applicable against a pinned upstream implementation,
  known numerical reference, or supported serial and multi-rank paths. Pin inputs,
  revisions, seeds, splits, and tolerances. Record what the parity check measures.
- [ ] Update paired `docs/operators/<category>/<operator>.md` and
  `<operator>_ZH.md` pages and both operator catalogs. Link English and Chinese
  beneath the title, use local-language links and real anchors, and keep YAML
  names, ports, fields, nested parameters, defaults, runnable examples, revisions,
  and checksums identical across languages. Describe actual execution, backend
  support, and limitations; update the paired limitations pages when applicable.
- [ ] Run targeted unit/negative/cleanup and parity tests, then
  `pytest tests/contract/test_user_documentation.py` and the operator and paired
  language contracts (`tests/contract/test_operator_docs.py`,
  `tests/contract/test_documentation_languages.py`), then `pytest`,
  `ruff check .`, and `mypy src/mi`. For submissions, follow `CONTRIBUTING.md` build checks
  (`python -m build`, `python -m twine check --strict dist/*`, and
  `python .github/scripts/check_distribution.py dist`). Record the environment,
  exact commands, results, and any gates that could not run.
