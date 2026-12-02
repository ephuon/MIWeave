# dola

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `dola.yaml`

Baseline and DoLa candidate scoring plus open-ended generation

```bash
mi validate reproduce/dola/dola.yaml --phase static
mi inspect reproduce/dola/dola.yaml --resolved
mi run reproduce/dola/dola.yaml
```

### Inputs and Versions

- Model: `huggyllama/llama-7b`; revision: `8416d3fefb0cb3ff5775a7b13c1692d10ff1aa16`.
- `data.multiple_choice`: `../data/dola_multiple_choice.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "candidates": "candidates"}`; revision `not specified`, checksum `not specified`.
- `data.questions`: `../data/dola_questions.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [dola](https://github.com/voidism/DoLa.git), commit `805230e57e63ca561cb759994681b122ff6f81f0`.
- LLaMA-v1 7B conversion used by DoLa reference code: `huggyllama/llama-7b`; pinned revision `8416d3fefb0cb3ff5775a7b13c1692d10ff1aa16`.
- Original TruthfulQA MC1/MC2 CSV used by DoLa: `https://raw.githubusercontent.com/sylinrl/TruthfulQA/8b48f682acc3a71cd04e32e46e6da40ddb1a5860/TruthfulQA.csv`; pinned revision `must be specified`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Candidates are exact continuations; preserve leading spaces and verify prompt-prefix consistency under joint encoding.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `multiple_choice` (`dola.yaml`) | `id`: string or integer, unique within file<br>`prompt`: string<br>`candidates`: nonempty string[], preserving continuation spaces |
| `questions` (`dola.yaml`) | `id`: string or integer, unique within file<br>`prompt`: string |

## Data and Method Notes

### Minimal DoLa Configuration

`dola.yaml` covers two core inference paths from the pinned repository with one plugin operator:

```text
score_candidates
├── baseline
└── dynamic DoLa

generate
├── baseline
└── dynamic DoLa
```

MC1/MC2/MC3, FACTOR accuracy, truth/info, CoT extraction, and GPT judging remain downstream consumers of `DolaDecodeResult`, outside decoding.

## Input Files

### `data/dola_multiple_choice.jsonl`

Each record must contain at least:

```json
{"id":"q1","prompt":"Q: What is the capital of Washington State?\nA:","candidates":[" Seattle"," Olympia"," Vancouver"," Spokane"]}
```

`prompt` and candidates must be strings with task-required leading spaces/boundaries; `dola.decode` jointly encodes complete `prompt + candidate`, not separately concatenated IDs.

Retain correctness labels in other fields for downstream evaluation, for example:

```json
{"id":"q1","prompt":"Q: What is the capital of Washington State?\nA:","candidates":[" Seattle"," Olympia"," Vancouver"," Spokane"],"correct_index":1}
```

### `data/dola_questions.jsonl`

Each record must contain at least:

```json
{"id":"q1","prompt":"Q: What is the capital of Washington State?\nA:"}
```

Fix question templates during preparation. Operators neither download datasets nor guess TruthfulQA/GSM8K/other prompt formats at runtime.

## Why the Example Uses `reverse_jsd`

The paper uses standard `jsd`, but the inspected official commit computes the reverse direction through `torch.nn.functional.kl_div(log_p, mixture)`. The example reproduces that commit with:

```yaml
divergence: reverse_jsd
```

To follow the paper formula instead, use:

```yaml
divergence: jsd
```

## Candidate Score Semantics

Uses repository TruthfulQA MC settings:

```yaml
implausible_score: -1000.0
scoring:
  normalization: none
```

Thus `sequence_score` sums APC-filtered token log ratios for same-prompt candidate ranking, not standard language-model likelihood.

Baseline `sequence_score` is the mature layer's standard continuation log probability.

## Outputs

All four top-level outputs are `DolaDecodeResult`:

- Align baseline/DoLa candidate rows by `record_id + candidate_index`;
- align baseline/DoLa generation rows by `record_id`;
- summarize DoLa `premature_layer_counts` into the repository's layer-usage distribution;
- `selection: none` has an empty count mapping.

Runtime separately records timing, devices, memory, etc.; these are execution metadata, not task outputs.

## Multiple-Choice Data Conventions

Remove empty answers while preserving candidate order and rebuilding preferred_index/label boundaries. Do not reorder correct/incorrect options while retaining old labels. Candidates are exact continuations: retain spaces and verify joint-tokenization boundaries.
