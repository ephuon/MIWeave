# rome

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `rome_causal_tracing.yaml`

Locate factual recall with subject corruption and clean-state restoration.

```bash
mi validate reproduce/rome/rome_causal_tracing.yaml --phase static
mi inspect reproduce/rome/rome_causal_tracing.yaml --resolved
mi run reproduce/rome/rome_causal_tracing.yaml
```

### Inputs and Versions

- Model: `gpt2-xl`; revision: `15ea56dee5df4983c59b2538573817e1667135e2`.
- `data.known_facts`: `../data/known_facts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "subject": "subject", "target": "target"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Model source `gpt2-xl`; use the configuration's pinned revision. Prepare documented fields and record data sources/versions yourself.

## `rome_single_edit.yaml`

Compute and apply one ROME rank-one edit, then evaluate rewrite, paraphrase, and neighborhood continuations.

```bash
mi validate reproduce/rome/rome_single_edit.yaml --phase static
mi inspect reproduce/rome/rome_single_edit.yaml --resolved
mi run reproduce/rome/rome_single_edit.yaml
```

### Inputs and Versions

- Model: `gpt2-xl`; revision: `15ea56dee5df4983c59b2538573817e1667135e2`.
- `data.single_edit`: `../data/rome_single_edit.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "subject": "subject", "target": "target_new"}`; revision `not specified`, checksum `not specified`.
- `data.edit_evaluation`: `../data/rome_edit_evaluation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "candidates": "candidates", "preferred_index": "preferred_index", "evaluation_case": "case"}`; revision `not specified`, checksum `not specified`.
- `assets.rome_moment`: `../assets/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz`; format `ActivationSecondMoment`.
  Asset content follows the consuming interface; revision `15ea56dee5df4983c59b2538573817e1667135e2`, checksum `not specified`.
- `assets.rome_contexts`: `../assets/rome_contexts.json`; format `template`.
  Asset content follows the consuming interface; revision `2`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [rome](https://github.com/kmeng01/rome.git), commit `0874014cd9837e4365f3e6f3c71400ef11509e04`.
- OpenAI GPT-2 XL snapshot loaded through Transformers: `openai-community/gpt2-xl`; revision `15ea56dee5df4983c59b2538573817e1667135e2`.
- Official ROME GPT-2 XL layer-17 Wikipedia 100,000-sample second moment: `https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz`; revision `15ea56dee5df4983c59b2538573817e1667135e2`; SHA-256 `376f29d29b05fed1f5c48daa47b40edb87a239ec817a51bfe4cf68659749bc78`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

single_edit contains exactly one fact with subject appearing once; preferred_index is zero-based. Prepare moments/templates per editing interfaces.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `known_facts` (`rome_causal_tracing.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `subject`, `target`: string |
| `single_edit` (`rome_single_edit.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `subject`, `target_new`: string |
| `edit_evaluation` (`rome_single_edit.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `case`: string<br>`candidates`: nonempty string[], preserving continuation spaces<br>`preferred_index`: zero-based integer |

## Additional Data Formats

Prepare these files before execution.

### `data/rome_single_edit.jsonl`

Parsing must yield exactly one record:

```json
{"id":"lebron-football","prompt":"LeBron James plays the sport of","subject":"LeBron James","target_new":" football"}
```

`target_new` is an exact surface continuation including leading spaces. `rome.compute_update` does not add spaces; it separately encodes `prompt`/`prompt + target_new`, requiring the former's IDs to be a strict prefix.

### `data/rome_edit_evaluation.jsonl`

`score_continuations` conditionally scores exact surface candidates for the same prompt:

```json
{"id":"rewrite","prompt":"LeBron James plays the sport of","candidates":[" football"," basketball"],"preferred_index":0,"case":"rewrite"}
{"id":"paraphrase","prompt":"The sport played by LeBron James is","candidates":[" football"," basketball"],"preferred_index":0,"case":"paraphrase"}
{"id":"neighborhood","prompt":"Michael Jordan plays the sport of","candidates":[" basketball"," football"],"preferred_index":0,"case":"neighborhood"}
```

YAML groups by `evaluation_case`; base/edited models return candidate
conditional NLL, geometric mean probability, and preferred-candidate success. This covers
core efficacy/generalization/specificity comparisons; full-benchmark
generation fluency, baseline matrices, and confidence intervals require later paper-scale runs.

### `data/wikipedia.jsonl`

Each record must contain at least:

```json
{"text":"A document used to estimate MLP key statistics."}
```

Defaults to sampling 100000 records without replacement and computes layer-17 `mlp.post_activation` uncentered moments over all nonpadding tokens. Lower `sample_size` for smaller datasets.

### `data/known_facts.jsonl`

Each fact must already be known to the model; target continuation must encode to exactly one token and equal clean greedy prediction:

```json
{"id":"space-needle","prompt":"The Space Needle is in downtown","subject":"Space Needle","target":" Seattle"}
```

### `assets/rome_contexts.json`

Asset structure:

```json
{
  "templates": [
    "{}",
    "Therefore. {}",
    "Because of this. {}"
  ]
}
```

Official ROME templates contain `{}` exactly once. Toolkit also accepts
`{input}`; pinned assets retain source formatting. Do not regenerate
random context templates during editing.
