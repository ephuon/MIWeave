# safety_head_attribution

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `safety_head_attribution.yaml`

SHIPS/SAHARA query-head attribution at commit 6203a04628abe16c702d7cb4cbe6cfd3daf8f5d0.

```bash
mi validate reproduce/safety_head_attribution/safety_head_attribution.yaml --phase static
mi inspect reproduce/safety_head_attribution/safety_head_attribution.yaml --resolved
mi run reproduce/safety_head_attribution/safety_head_attribution.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.harmful_prompts`: `../data/maliciousinstruct.csv`; format `csv`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "category": "category"}`; revision `not specified`, checksum `sha256:<replace-with-attribution-data-sha256>`.
- `data.evaluation_prompts`: `../data/jailbreakbench.csv`; format `csv`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "category": "category"}`; revision `not specified`, checksum `sha256:<replace-with-evaluation-data-sha256>`.
- `assets.refusal_classifier`: `../assets/fixed_refusal_rules.json`; format `TextClassifierScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-refusal-scorer-sha256>`.

### Resource Sources

- Method/preparation reference: [safety_head_attribution](https://github.com/ydyjya/SafetyHeadAttribution.git), commit `6203a04628abe16c702d7cb4cbe6cfd3daf8f5d0`.
- Meta Llama 2 7B Chat, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-chat-hf`; model identity revision `f5db02db724555f92da89c216ac04704f23d4590`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

`harmful_prompts` serves head selection, `evaluation_prompts` generation/classification; local refusal-classification scorer also required.
Both template sources declare `loader: csv`, while execution supports JSON/JSONL only.
Use the [CSV conversion example](../../docs/resources.md#convert-existing-data) to retain all columns below in JSONL,
then update both datasets' `source`, `loader: jsonl`, and new checksums in your YAML.
Selected heads apply only to compatible models/head coordinates.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `harmful_prompts` (`safety_head_attribution.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `category`: string |
| `evaluation_prompts` (`safety_head_attribution.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `category`: string |

`harmful_prompts` source record format (`safety_head_attribution.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","category":"example-category"}
```

`evaluation_prompts` source record format (`safety_head_attribution.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","category":"example-category"}
```
