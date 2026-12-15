# Design an operator

## Design Gate

Start with the exact missing operation and the intended caller or DAG edge. Run
the registry and limitations queries from the [reproduce workflow](reproduce.md)
and record what was checked. Complete each decision before editing code.

1. **Composition.** Compare existing operators and typed artifact reuse against
   the required scientific behavior. If a valid composition exists, return its
   verified DAG to `reproduce`. If existing operators cannot express it, identify
   the smallest missing reusable operation or the coupled protocol that has to
   stay together. Use the [boundary rules](../references/paradigms.md#choosing-operator-boundaries).
2. **Artifact contract.** Identify producers and consumers. Reuse an existing
   `PortDefinition` and artifact only if model identity, coordinates, payload,
   multiplicity, and provenance match. Justify any schema extension through a
   real consumer, versioning, and a migration path.
3. **Lifecycle and memory.** Mark when model forwards, hooks, gradients, decode
   caches, or training state are live. Define ownership, rollback and cleanup on
   success and failure. Estimate peak tensors and persistent artifacts, define
   budgets, and decide how devices/ranks share or merge state. Keep shared or
   synchronized forward work together where splitting would violate invariants.

Record the outcome and unresolved decisions. When a contract is unresolved,
finish the design with those gaps visible before beginning implementation.

## Operator Spec Card

| Field | Fill in before implementation |
| --- | --- |
| Identity | Proposed YAML `name`, category, algorithm, paper/commit and protocol variant, intended caller |
| Gate evidence | Existing compositions rejected or adopted, proposed granularity, rationale, reusable artifacts |
| Inputs and outputs | For each port, name, `type_name`, requiredness, `accepts_many`, `accepted_types`, payload, identity, and output emission conditions |
| Parameters | `StrictParams` model with types/ranges, required keys, defaults, alias/mutual-exclusion rules, unknown-key rejection, and nested models |
| Coordinates and data | Required JSONL fields/groups, model components and explicit layer/token/head/unit coordinates, masks/span semantics and tokenizer contract |
| Capabilities | Supported backends, required `ModelOperation` values, base/derived handle requirements, and `allows_multiple_models` |
| Parallel and memory | `ParallelStrategy`/`parallel_version`, partition/merge/order, synchronization and tested devices, memory/persistence bounds |
| Lifecycle | Reads/writes, forward/generation stages, hook and gradient ownership, exception cleanup, model identity and state restoration |
| Versioning | `implementation_version`, cache impact, compatibility exports, and schema/migration decisions |
| Verification | Minimal positive/negative/cleanup fixtures, parity target and tolerances or rationale for omission, and EN/`_ZH.md` documentation plan |

## Choose the implementation venue

In an external project, deliver the completed Spec Card and applicable
[implementation checklist](../references/operator-contract-checklist.md).
Use bundled recipe and limitation evidence for the card. Mark claims about
available operators, accepted payloads, and registration as provisional until
verified in a checkout with the live registry. An empty bundled operator search
cannot establish that a primitive is missing.
Guide the user to open a MIWeave source checkout, clone the upstream repository,
or use a fork for contribution. Keep the installed package intact. Operator
registration is done in MIWeave source through the registry and built-in mappings.

In an authorized source checkout, create
`src/mi/operators/<category>/<operator>/{__init__.py,params.py,spec.py,operator.py}`,
wire the definition in `registry.py`, and add callable and version mappings in
`builtin.py`. Verify using `query_miweave.py operator <name>` with the live registry.
Add tests and paired documentation/catalog entries as described in the
[contract checklist](../references/operator-contract-checklist.md).

## Verify in layers

1. Run targeted positive, negative, and exception-cleanup tests, including
   invalid parameters and payloads. Verify state restoration and hook removal.
2. Run parity fixtures where applicable with pinned upstream or known numerical
   references and supported serial/multi-rank paths. Explain omissions in the card.
3. Run documentation contracts and the full default suite.
4. Check lint and types.

```bash
pytest tests/contract/test_user_documentation.py
pytest
ruff check .
mypy src/mi
```

Record environment, commands, results, and remaining gaps. Verify a tiny offline
config through resolved inspection, static/output validation, and execution for
the intended call path when supported. Hand the verified YAML name, ports,
parameters, and sample config back to `reproduce`. Send failing configs to
[diagnose](diagnose.md) with the Spec Card and evidence.
