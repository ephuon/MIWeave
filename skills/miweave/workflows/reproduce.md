# Reproduce a method or adapt a recipe

## 1. Fix the protocol and outline the DAG

Record the paper and upstream commit, scientific question, baseline and treatment,
model/tokenizer identity, dataset and split, interventions, metric, and expected
outputs. Identify any missing decisions that affect reproducibility. Ask the user
when evidence is insufficient to fix a coordinate, resource, or variant.

Choose a `canonical` paper protocol or a documented `repository_variant` and
compare changes in objective, data, model, hooks, and evaluation explicitly.
Keep separate YAMLs, pinned resources and checksums, and result labels for each.
Treat a reduced repository protocol as evidence for its own scope. In a source
checkout, consult the method's `reproduce/<method>/README.md` and YAML. In an
external project, use the bundled [paradigms](../references/paradigms.md) and
[recipe index](../references/recipes-index.md).

Sketch a typed DAG from data and resources through computation, state changes,
baseline, treatment, and evaluation. For each node specify inputs, outputs, model
identity, ordering, coordinates, and which work shares a forward pass or hook
lifecycle. Keep common artifacts reusable. Keep coupled graph, training, or
scoring state inside its protocol operator when splitting changes semantics or
requires large intermediate artifacts.

## 2. Run Gap Analysis

Use the active interpreter and the actual absolute skill directory in place of
`/path/to/miweave-skill`.

```bash
python /path/to/miweave-skill/scripts/query_miweave.py env
python /path/to/miweave-skill/scripts/query_miweave.py recipes --search contrastive
python /path/to/miweave-skill/scripts/query_miweave.py operators --category directions
python /path/to/miweave-skill/scripts/query_miweave.py ports --produces ResidualDirection
python /path/to/miweave-skill/scripts/query_miweave.py operator build_contrastive_mean_direction
python /path/to/miweave-skill/scripts/query_miweave.py limitations --operator define_intervention
```

For each candidate step record the exact name, typed ports, accepted artifact
shapes, parameter and coordinate semantics, supported backend and operations,
parallel behavior, and relevant [runtime boundaries](../references/limitations-and-traps.md).
Match available operations and coordinates to the model backend and architecture.
`ports` looks up declared types and accepted types. Core static validation also
accepts `RecordNeuronSelection` where the input declares `Selection`, so check
that port type too when searching for a consumer. Inspect payload shape separately.
For example, `select_unit_score_contrast` can feed `knowledge_neurons.refine`
when the data has the required fact and relation groups. Wire the resulting
fact-group selection into `define_intervention` and keep those group values in
`score_targets` data so it can match each record to its plan.
Check that grouping and output multiplicity survive each edge.
Try valid compositions before concluding a primitive is missing. In bundled-only
mode, treat recipe appearances as examples and verify contracts in the live
environment before asserting that a composition works.

If a step cannot be expressed faithfully, hand off to
[design-operator](design-operator.md) with the citation/variant, missing operation,
position in the DAG, candidate operators and why each fails, intended input and
output payloads, backend/coordinates, and smallest fixture. Resume this workflow
when a verified implementation is available. If evidence is limited to bundled
metadata, describe the gap as provisional.

## 3. Prepare JSONL and author the config

- Put one record per line with a unique string or integer ID. Provide a small
  representative source-row example showing the required types, class labels,
  paired members, and split/group columns. Keep protected or evaluation data out
  of training. Preserve case, whitespace, and prompt framing where significant.
- `fields` maps operator-facing keys to source columns. Map both sides explicitly.
  Declare `groups` as group names mapped to source columns and record their valid
  values. Declare `pairing.mode` and member fields for paired inputs. Keep
  candidates and expected labels aligned to the intended record/group IDs.
- Render the exact prompt or chat template first. Then use the pinned runtime
  tokenizer and the declared special-token, padding, truncation, and overflow
  policies to derive coordinates. Verify any supplied `input_ids` against the
  runtime vocabulary and recompute half-open token spans `[start, end)` for the
  actual tokenization. Check clean/corrupt alignment and single-token targets
  where required. Keep model components and layer conventions explicit.
- Pin model/tokenizer revisions, file checksums and typed asset identities where
  required. When a preparation script exists, check which protocol it prepares.
  Run repository preparation commands from the checkout root with appropriate
  shell-relative paths. Determine YAML paths independently from the YAML's
  own directory. Supply equivalent JSONL and assets manually in external projects.
- Write a full `mi.core/v1` YAML with pinned environment, named data/assets and
  runtime settings, unique step IDs, explicit parameters, and `$steps.<id>.<port>`
  outputs. Keep derived model handles separate for baseline and treatment. If
  scoring and generation share an additive direction, create separate plans with
  `schedule: forward` for `score_model` and `schedule: prompt_only` for prompt
  injection during `generate_text`.
- For a `capture_activations` → `train_probe` chain, every record in a task
  needs the same token ID, text, and annotations at each probed token slot.
  If using an explicit split, map `split_field` and supply nonempty
  `train_values`, `validation_values`, and `test_values`. The current probe
  pools validation and test records for evaluation. For `compute_v_information`,
  set `controls: [zero_input]` in `train_probe` and preserve both prediction
  variants with matching record IDs, labels, and coordinates.

## 4. Validate and run the smallest meaningful case

Create a separate smoke YAML with local data and writable scratch cache/output
paths. Use `backend: toy` and `source: toy` only when the operators, coordinates,
and protocol can be checked on that backend. Otherwise use a compatible local
or already cached model and tiny representative data. For masked-LM operators such as
`attribute_units` and `score_targets`, `builtin://tiny-bert` under the
`transformers` backend provides an offline fixture for the required `masked_lm`
operation. Its inherited tokenizer recognizes `<mask>` and single-token test
strings such as `<17>`. Make any substitutions explicit and preserve the critical data/step contracts. Report an unavailable
compatible offline runtime as a blocked smoke test.

```bash
mi inspect smoke.yaml --resolved
mi validate smoke.yaml --phase static
mi validate smoke.yaml --phase output
mi run smoke.yaml
```

At each gate inspect outputs before continuing. Resolved inspection shows path
expansion but does not check existence. Output validation is cumulative preflight.
Read the manifest's `outputs` entries and load each requested artifact from its
`storage_location`. Check `artifact_type`, payload fields, counts, coordinates,
and baseline/treatment differences. In a `MetricTable` from V-information,
verify one row per expected task/component/layer/token slot and the count of
matched conditional and zero-input observations. Hand off a failure to
[diagnose](diagnose.md) with the command, issue, and reduced sample. Once the
smoke checks pass, repeat inspection and validation for the full pinned config
before any full run. Return the config and JSONL contract, Gap Analysis, protocol
notes, and verification evidence including which gates ran.
