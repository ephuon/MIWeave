# concept_depth

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) first. This directory contains canonical/repository_variant protocols; run independently with their own resources/settings.

## `concept_depth.yaml`

Reproduce the paper 80/20 layerwise linear-probe method at fixed repository commit 4902d58365f7cdc603cfe71c0b627dfbcd1a1125.

```bash
mi validate reproduce/concept_depth/concept_depth.yaml --phase static
mi inspect reproduce/concept_depth/concept_depth.yaml --resolved
mi run reproduce/concept_depth/concept_depth.yaml
```

### Inputs and Versions

- Model: `google/gemma-2b`; revision: `<replace-with-fixed-model-revision>`.
- `data.concept_examples`: `../data/concept_depth_examples.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "label": "label", "dataset_id": "dataset_id", "noise_variant": "noise_variant"}`; revision `not specified`, checksum `sha256:<replace-with-concept-data-sha256>`.

### Resource Sources

- Method/preparation reference: [concept_depth](https://github.com/Luckfort/CD.git), commit `4902d58365f7cdc603cfe71c0b627dfbcd1a1125`.
- Google Gemma 2B pinned snapshot for Concept Depth: `google/gemma-2b`; pinned revision `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`.

## `concept_depth_repository_variant.yaml`

Reproduce the fixed repository 60/40 sklearn L2-logistic layer-probe variant at commit 4902d58365f7cdc603cfe71c0b627dfbcd1a1125.

```bash
mi validate reproduce/concept_depth/concept_depth_repository_variant.yaml --phase static
mi inspect reproduce/concept_depth/concept_depth_repository_variant.yaml --resolved
mi run reproduce/concept_depth/concept_depth_repository_variant.yaml
```

### Inputs and Versions

- Model: `google/gemma-2b`; revision: `<replace-with-fixed-model-revision>`.
- `data.concept_examples`: `../data/concept_depth_examples.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "label": "label", "dataset_id": "dataset_id", "noise_variant": "noise_variant", "probe_split": "probe_split"}`; revision `not specified`, checksum `sha256:<replace-with-concept-data-sha256>`.

### Resource Sources

- Method/preparation reference: [concept_depth](https://github.com/Luckfort/CD.git), commit `4902d58365f7cdc603cfe71c0b627dfbcd1a1125`.
- Google Gemma 2B pinned snapshot for Concept Depth: `google/gemma-2b`; pinned revision `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Random splitting needs ≥2 records per class; repository_variant additionally needs probe_split=train/validation/test and data passed to train_probe.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `concept_examples` (`concept_depth.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`, `dataset_id`, `noise_variant`: string<br>`label`: string or integer; class values follow step parameters |
| `concept_examples` (`concept_depth_repository_variant.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`, `dataset_id`, `noise_variant`, `probe_split`: string<br>`label`: string or integer; class values follow step parameters |

`concept_examples` source record format (`concept_depth.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":0,"dataset_id":"example-dataset","noise_variant":"none"}
```

`concept_examples` source record format (`concept_depth_repository_variant.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":0,"dataset_id":"example-dataset","noise_variant":"none","probe_split":"train"}
```
