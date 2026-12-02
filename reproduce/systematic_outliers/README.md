# systematic_outliers

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) first. This directory contains canonical/repository_variant protocols; run independently with their own resources/settings.

Both configurations preserve actual probability-tensor `source_dtype` through `capture_attention_maps`.
`score_attention_outliers` validates row sums using explicit source precision, allowing normal FP16/BF16 rounding,
while rejecting nonfinite/negative probabilities and excessive row-sum errors; no renormalization or paper-threshold changes.
Legacy artifacts without dtype retain strict checks; recapture using the new capture version.
See [attention precision](../../docs/execution.md#shared-results-and-numerical-settings) for cache versions/numerical boundaries.

## `systematic_outliers.yaml`

Paper-canonical activation, weight, and attention outlier rules, audited against commit 5559abed0cce13875659a8be29dff0f5088cc376.

```bash
mi validate reproduce/systematic_outliers/systematic_outliers.yaml --phase static
mi inspect reproduce/systematic_outliers/systematic_outliers.yaml --resolved
mi run reproduce/systematic_outliers/systematic_outliers.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.analysis_prompts`: `../data/systematic_outlier_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "text", "token_class": "token_class"}`; revision `not specified`, checksum `sha256:<replace-with-prompt-data-sha256>`.

### Resource Sources

- Method/preparation reference: [systematic_outliers](https://github.com/an-yongqi/systematic-outliers.git), commit `5559abed0cce13875659a8be29dff0f5088cc376`.
- Meta Llama 2 7B base, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-hf`; model identity revision `01c7f73d771dfac7d292323805ebc428287df4f9`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.

## `systematic_outliers_repository_variant.yaml`

Repository column-ratio and sequence-fraction rules at fixed commit 5559abed0cce13875659a8be29dff0f5088cc376.

```bash
mi validate reproduce/systematic_outliers/systematic_outliers_repository_variant.yaml --phase static
mi inspect reproduce/systematic_outliers/systematic_outliers_repository_variant.yaml --resolved
mi run reproduce/systematic_outliers/systematic_outliers_repository_variant.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.analysis_prompts`: `../data/systematic_outlier_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "text", "token_class": "token_class"}`; revision `not specified`, checksum `sha256:<replace-with-prompt-data-sha256>`.

### Resource Sources

- Model source `meta-llama/Llama-2-7b-hf`; use the configuration's pinned revision. Prepare documented fields and record data sources/versions yourself.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

token_class groups records; lengths/layer counts must satisfy recipes. Validate low-precision probabilities by captured source_dtype without editing probabilities/metadata to bypass checks.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `analysis_prompts` (`systematic_outliers.yaml`, `systematic_outliers_repository_variant.yaml`) | `record_id`: string or integer, unique within file<br>`text`, `token_class`: string |

`analysis_prompts` source record format (`systematic_outliers.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","text":"The Eiffel Tower is located in","token_class":"example-class"}
```
