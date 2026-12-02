# memit

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `memit_mass_edit.yaml`

Compute and apply one batch of MEMIT edits, then evaluate continuation and generation quality.

```bash
mi validate reproduce/memit/memit_mass_edit.yaml --phase static
mi inspect reproduce/memit/memit_mass_edit.yaml --resolved
mi run reproduce/memit/memit_mass_edit.yaml
```

### Inputs and Versions

- Model: `EleutherAI/gpt-j-6B`; revision: `47e169305d2e8376be1d31e765533382721b2cc1`.
- `data.statistics_corpus`: `../data/wikipedia.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"input": "text"}`; revision `not specified`, checksum `not specified`.
- `data.mass_edits`: `../data/memit_mass_edits.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "subject": "subject", "target": "target_new", "edit_key": "relation_id"}`; revision `not specified`, checksum `not specified`.
- `data.edit_evaluation`: `../data/memit_edit_evaluation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "candidates": "candidates", "preferred_candidate": "preferred_candidate", "evaluation_case": "case", "edit_case": "edit_case"}`; revision `not specified`, checksum `not specified`.
- `data.generation_evaluation`: `../data/memit_generation_evaluation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "reference": "references", "edit_case": "edit_case"}`; revision `not specified`, checksum `not specified`.
- `assets.memit_base_context`: `../assets/memit_base_context.json`; format `template`.
  Asset content follows the consuming interface; revision `1`, checksum `not specified`.
- `assets.memit_generated_contexts`: `../assets/memit_generated_contexts.json`; format `template`.
  Asset content follows the consuming interface; revision `1`, checksum `not specified`.
- `assets.counterfact_text_scorer`: `../assets/counterfact_text_scorer.json`; format `scorer`.
  Asset content follows the consuming interface; revision `mi-counterfact-scorer-v1`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [memit](https://github.com/kmeng01/memit.git), commit `80426fd9316cf9a50c5ba15e0912f2c2c5bfe84b`.
- EleutherAI GPT-J 6B mirrored by ModelScope for MEMIT: `AI-ModelScope/gpt-j-6b`; model identity revision `47e169305d2e8376be1d31e765533382721b2cc1`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

mass_edits prompts contain subject once, with unique (subject,relation_id) and prompts; statistics_corpus must satisfy sample_size or use sample_size:null. Complete candidate/reference examples below.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `statistics_corpus` (`memit_mass_edit.yaml`) | `text`: string |
| `mass_edits` (`memit_mass_edit.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `subject`, `target_new`, `relation_id`: string |
| `edit_evaluation` (`memit_mass_edit.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `case`, `edit_case`: string<br>`candidates`: object mapping candidate names → exact continuation strings<br>`preferred_candidate`: string (candidate name) |
| `generation_evaluation` (`memit_mass_edit.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `edit_case`: string<br>`references`: string or nonempty string[] |

## Data and Method Notes

### Minimal MEMIT Reproduction

`memit_mass_edit.yaml` expresses a complete minimal batch-fact workflow:

```text
statistics_corpus
├── moment_l3 ─┐
├── moment_l4 ─┤
├── moment_l5 ─┤
├── moment_l6 ─┤
├── moment_l7 ─┤
└── moment_l8 ─┴── memit.compute_updates.updates
                         ▲
mass_edits ──────────────┤
base/generated contexts ─┘
                         │
                         ▼
              apply_weight_updates.model
                         │
edit_evaluation ─────────┼── score_continuations (edited)
edit_evaluation ───────────── score_continuations (baseline)

generation_evaluation ───┼── generate_text
                         └── evaluate_generation_quality
```

Uses paper GPT-J settings: layers 3–8, `moment_weight=15000`, 25 target-vector optimization steps, learning rate 0.5, norm cap 0.75. Also covers CounterFact rewrite/paraphrase/neighborhood comparisons, generation entropy, reference similarity; omits outer batching for 10,000 edits, scale sweeps, and plots.

## 1. Editing Data

### `data/memit_mass_edits.jsonl`

Each row is a `MassFactEditRecord`:

```json
{"id":"lebron-football","prompt":"LeBron James plays the sport of","subject":"LeBron James","target_new":" football","relation_id":"plays-sport"}
{"id":"jordan-baseball","prompt":"Michael Jordan plays the sport of","subject":"Michael Jordan","target_new":" baseball","relation_id":"plays-sport"}
```

Requirements:

- `id` is unique across the edit batch;
- `prompt` is complete subject-containing text, not a Python format string with `{}`;
- subject occurs once or the loader resolves an explicit `TextSpan`;
- `target_new` is an exact surface continuation, preserving all whitespace;
- `relation_id` is stable `edit_key`; prompts for the same subject/relation use identical values;
- `(subject, relation_id)` is unique within an edit batch.

No leading space is added automatically. In this English GPT-J example, spaces in `" football"` are part of target text. Encodes `prompt` and `prompt + target_new` separately, requiring the former's IDs to be a strict prefix; otherwise reports ambiguous continuation boundaries.

## 2. Context Assets

The reference groups contexts into original prompts and expanded prompts generated from fixed prefixes. Toolkit freezes actual templates into two Assets instead of generating them during editing.

### `assets/memit_base_context.json`

```json
{
  "templates": [
    "{input}"
  ]
}
```

### `assets/memit_generated_contexts.json`

Structure only: strict reproductions should use five actual templates from a fixed reference run and record revision/checksum:

```json
{
  "templates": [
    "The frozen prefix. {input}",
    "Therefore, the frozen prefix. {input}",
    "Because of the frozen prefix. {input}",
    "I recall the frozen prefix. {input}",
    "You mentioned the frozen prefix. {input}"
  ]
}
```

Target optimization flattens groups and weights all six templates equally. Keys average within groups then across groups, matching different `compute_z.py`/`compute_ks.py` aggregation in the pinned commit.

Every template must contain `{input}` exactly once and preserve a locatable subject.

## 3. Second-Moment Corpus

### `data/wikipedia.jsonl`

Each record must contain at least:

```json
{"text":"A document used to estimate MLP key statistics."}
```

Calls `compute_activation_second_moment` separately for layers 3–8. Step seeds include IDs, so samples need not match across layers. For shared samples, prepare a fixed subset and use `sample_size: null` throughout. Each step computes uncentered `mlp.post_activation` moments over all nonpadding tokens.

Default `sample_size: 100000` follows paper GPT-J. Below 100,000 records, lower `sample_size` consistently in all six steps. Reused moments must match model fingerprint, layer, component, and feature coordinates.

## 4. Candidate Continuation Evaluation

### `data/memit_edit_evaluation.jsonl`

Each row stores a prompt, one/two exact continuation candidates, and the intended winner:

```json
{"id":"lebron-rewrite","prompt":"LeBron James plays the sport of","candidates":{"new":" football","true":" basketball"},"preferred_candidate":"new","case":"rewrite","edit_case":"lebron-football"}
{"id":"lebron-paraphrase","prompt":"The sport played by LeBron James is","candidates":{"new":" football","true":" basketball"},"preferred_candidate":"new","case":"paraphrase","edit_case":"lebron-football"}
{"id":"kobe-neighborhood","prompt":"Kobe Bryant plays the sport of","candidates":{"new":" football","true":" basketball"},"preferred_candidate":"true","case":"neighborhood","edit_case":"lebron-football"}
```

`score_continuations` computes mean NLL, geometric mean probability, and tokenwise greedy matches per candidate:

- rewrite/paraphrase succeeds when `new` mean NLL is below `true`;
- neighborhood succeeds when `true` mean NLL is below `new`;
- currently emits per-record `evaluation.payload.rows`, without automatic `group_by`/`unit_by`/`harmonic_mean_groups` aggregation;
- afterward average prompts by `edit_case`, then facts equally for ES/PS/NS; their harmonic mean gives editing score;
- recompute success with strict candidate `mean_nll` comparisons to avoid order-dependent ties; for one candidate use `greedy_match`, not the always-true single-candidate success flag.

Every exact-surface candidate must satisfy joint-encoding strict-prefix requirements.

## 5. Generation Quality Evaluation

### `data/memit_generation_evaluation.jsonl`

Multiple prompts per fact share `edit_case` and identical reference lists:

```json
{"id":"lebron-gen-1","prompt":"LeBron James is known for","references":["A fixed reference text about football."],"edit_case":"lebron-football"}
{"id":"lebron-gen-2","prompt":"LeBron James became famous because","references":["A fixed reference text about football."],"edit_case":"lebron-football"}
```

`generate_text` runs `top-k=5` multinomial sampling on base/edited models; `max_total_tokens: 100` sets total length, `stop_on_eos: false` prevents early EOS stopping. Seeds derive from runtime/step/record/return index; different steps do not guarantee common random numbers, while identical settings/IDs repeat. `evaluate_generation_quality` concatenates `prompt + generated_text`, applies reference NFKD/double-newline/end-marker cleanup, then groups by `edit_case`:

- whitespace-tokenized bigram/trigram entropy;
- raw word-frequency cosine against the group's first reference;
- per-fact and equal-fact overall means.

These metrics differ from reference NLTK/frozen TF-IDF. For original-paper metrics, evaluate saved generations with a separate pinned tokenizer/vectorizer; do not directly compare current reference_similarity to paper values.

### `assets/counterfact_text_scorer`

`evaluate_generation_quality` ignores scorer; that asset does not change tokenization/vocabulary/similarity.
The recipe still declares it, so its file must exist and pass validation. For built-in metrics alone,
remove both quality steps' `scorer` references and
the `environment.assets.counterfact_text_scorer` declaration from your configuration to avoid preparing it.
Retain other assets/editing steps. See actual output types, fields, and definitions in
[generation quality](../../docs/operators/evaluation/evaluate_generation_quality.md).

## 7. State and Failure Semantics

`memit.compute_updates` temporarily applies solved earlier-layer deltas only to a private working model, cleaned on success/failure; Environment remains unchanged. `apply_weight_updates` then independently clones and applies all returned `WeightUpdateSet` together.

Therefore:

- baseline continuation/generation always reads the unedited Environment model;
- edited continuation/generation reads only `apply_memit_edit.model`;
- failed moments, optimization, or solving produce no partially edited model;
- top-level `outputs` selects final persistence of moments, updates, and edited models.

## 8. Coverage Boundaries

The configuration currently covers:

- Old-memory second moments for six editing layers;
- batched target-representation optimization;
- two-level context aggregation;
- layerwise activation recapture/equal division of remaining residuals;
- multilayer low-rank weight-update solving;
- update application on independent model copies;
- base/edited candidate-continuation probability comparison;
- per-candidate efficacy/paraphrase/specificity scores, aggregated after running;
- whitespace n-gram entropy and word-frequency reference similarity.

Omits NLTK/frozen TF-IDF, online prefix generation, z-file caching, benchmark-batch resume loops, random layers, other fact-token strategies, 10k curves, essence perplexity, outer confidence intervals, plots.

## FastMEMIT Precomputation Budget Comparison

Fix GPT-J, editing facts, and contexts; start each budget from base model. Use
[pretokenized data and exact budgets](../../docs/resources.md#pretokenized-data-and-exact-token-budgets)
to prepare nested corpora; all six layers read the same budget file with `sample_size: null`.
Check each moment's `token_count`, then aggregate candidate `rows` into ES/PS/NS/editing scores as above.
Keep templates/editing settings fixed; omit generation data/scorer/steps when not measuring quality.
Without a full-precomputation baseline, results compare budget trends but cannot establish performance retention against the paper's full baseline.
