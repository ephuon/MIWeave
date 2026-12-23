# Diagnose a config or run

Record the YAML path, shell working directory, exact command, interpreter and
MIWeave installation, model/tokenizer resources, expected behavior, and failing
JSON issue or traceback. Preserve the failing case and reduce a copy to the
smallest data and operator chain that exhibits the issue. Keep smoke artifacts
in a separate output/cache location.

## Find the earliest failing phase

Start with `mi inspect CONFIG.yaml --resolved`. This command performs parse and
static checks and prints `_resolved_paths` after they pass. It can display paths
whose files do not exist. Next run the validation gates in order and stop on the
first failing phase. Each gate includes the preceding phases. Use the issue's
`phase`, `code`, `field_path`, `expected`, and `observed` when present. Exit code
`0` means the requested check succeeded. Shell/argument parsing errors can also
return `2`, so inspect the actual issue before editing the YAML.

| `mi validate` phase | Exit | Inspect and fix |
| --- | --- | --- |
| `parse` | `2` | Check YAML syntax, path to the config itself, `schema_version`, required structure, and strict Core schema errors. |
| `static` | `2` | Check unknown operators or `StrictParams`, required params/ports, duplicate IDs, missing/cyclic references, multiplicity and declared types. Use the live `operator` and `ports` queries. |
| `resolve` | `3` | Use `_resolved_paths` and verify the actual files, immutable model/tokenizer revisions, checksums, and placeholders. Audit YAML-relative and CWD-relative paths separately. |
| `capability` | `4` | Check installed implementation, supported backend, required `ModelOperation`, model components, layer limits and model identity. A backend can support an operator while the specific model lacks an operation. |
| `dataset` | `4` | Verify loader, JSONL fields/types, unique IDs, groups, pairing, tokenization and spans. Use a representative failing row and inspect the normalized data contract. |
| `runtime` | `5` | Check model loading, tokenizer/runtime compatibility, device/dtype, runtime data constraints and relevant dependencies. If preflight succeeds and an operator fails during `mi run`, inspect its inputs, payloads, hooks, state, and execution strategy. |
| `output` | `5` | Cache and output paths must be directories or have writable ancestors. Keep per-protocol and scratch outputs distinct. |

```bash
mi inspect CONFIG.yaml --resolved
mi validate CONFIG.yaml --phase parse
mi validate CONFIG.yaml --phase static
mi validate CONFIG.yaml --phase resolve
mi validate CONFIG.yaml --phase capability
mi validate CONFIG.yaml --phase dataset
mi validate CONFIG.yaml --phase runtime
mi validate CONFIG.yaml --phase output
```

## Audit paths and coordinates

- Read `declared` and `resolved` from `_resolved_paths` for the failing field
  and compare them relative to the YAML directory. A missing input produces
  `MI-PATH-001` at `resolve`, with the attempted absolute path in `observed`. Local
  data, typed assets, cache and output paths are relative to the YAML. Make local
  model/tokenizer paths explicit with `./` or `../` to disambiguate provider IDs.
  CLI config arguments and preparation commands use the shell's working directory.
  Moving the YAML can change resolved resources even with identical path strings.
- Re-render one failing prompt using the intended template and tokenizer revision.
  Check special tokens, left/right padding or truncation, sequence lengths,
  vocabulary and any supplied IDs, and half-open spans `[start, end)`. Verify that
  offset-from-end and span positions refer to the intended valid tokens. Compare
  model components, layer indices, and neuron/head positions against the actual
  model. Check whether the operator uses the input, prefill, or generated positions.

## Check static-valid runtime traps

Use `python <skill-dir>/scripts/query_miweave.py operator <name>` for live metadata
and use the `limitations` query for operators or a connection pair, for example
`limitations --operator 'select_units -> define_intervention'`.
Use all three categories in [limitations and traps](../references/limitations-and-traps.md).

- Check the actual producer payload and the consumer's layout and model identity.
  A per-record selection containing `records` lacks the top-level `layers` or
  `groups` expected by the global intervention parser. `--phase output` can
  pass for `select_units` → `define_intervention` because preflight does not
  execute the steps. `mi run` can reach the consuming `score_targets` step and
  emit `MI-RUN-001` after trying to parse `component` as a layer index.
- Check parameter use in the selected execution path. A declared option may be
  unused, such as `per` in `select_units`. Verify effective algorithm and grouping
  before changing parameter values or adding steps.
- Check whether a familiar name matches the calculation. For example,
  `compute_cett_contributions` and the dedicated H-Neurons operator have different
  denominator semantics. Validate output type, record count, and baseline before
  interpreting values. Confirm the selected paper or repository variant.

When multiple faults are present, rerun after fixing the first one. For example,
`MI-PARAM-001` identifies an unknown key at `steps.<id>.params.<key>`. Once the
key is removed, `MI-CAP-006` can report a missing language-model operation at
`steps.<id>.operator`. Compare its `expected` operations with `observed.operations`
and `observed.family`. `toy` can appear in the registry's backend list and still
lack `masked_lm` for the requested operator.

## Verify a minimal fix

Change one root cause at a time, repeat the failing phase, then repeat resolved
inspection and cumulative static/output validation on the fixed smoke YAML.
Run `mi run` with offline `toy` if supported, or with a tiny compatible local
setup, and inspect actual artifacts before scaling. State the earliest root
cause, minimal patch, completed checks, and any limits on the evidence. Return to
[reproduce](reproduce.md) for adaptation once the original fault is isolated.
If the required primitive or conversion is genuinely missing, hand off to
[design-operator](design-operator.md) with the exact payload boundary and failure.
