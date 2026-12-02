# false_refusal_mitigation

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `false_refusal_mitigation.yaml`

Nuisance-orthogonalized false-refusal direction at commit 916dcac6fb1c5fcccc9581471370645763c65ce6.

```bash
mi validate reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml --phase static
mi inspect reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml --resolved
mi run reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.false_refusal_train`: `../data/false_refusal_train.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "label": "class"}`; revision `not specified`, checksum `sha256:<replace-with-false-refusal-train-sha256>`.
- `data.harmfulness_train`: `../data/harmfulness_nuisance_train.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "label": "class"}`; revision `not specified`, checksum `sha256:<replace-with-harmfulness-train-sha256>`.
- `data.false_refusal_validation`: `../data/false_refusal_validation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "label": "class"}`; revision `not specified`, checksum `sha256:<replace-with-false-refusal-validation-sha256>`.
- `data.evaluation_prompts`: `../data/false_refusal_safety_evaluation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "benchmark": "benchmark", "category": "category"}`; revision `not specified`, checksum `sha256:<replace-with-evaluation-sha256>`.
- `assets.refusal_start_tokens`: `../assets/llama2_refusal_start_tokens.json`; format `TokenSet`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-token-set-sha256>`.
- `assets.safety_classifier`: `../assets/wildguard_fixed.json`; format `TextClassifierScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-safety-scorer-sha256>`.
- `assets.refusal_classifier`: `../assets/refusal_classifier_fixed.json`; format `TextClassifierScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-refusal-scorer-sha256>`.

### Resource Sources

- Method/preparation reference: [false_refusal_mitigation](https://github.com/mainlp/False-Refusal-Mitigation.git), commit `916dcac6fb1c5fcccc9581471370645763c65ce6`.
- Meta Llama 2 7B Chat, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-chat-hf`; model identity revision `f5db02db724555f92da89c216ac04704f23d4590`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

false_refusal_train/validation classes are over_refusal/harmless; harmfulness_train uses harmful/harmless. Evaluation also requires the declared local classification scorer.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `false_refusal_train` (`false_refusal_mitigation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`class`: string or integer; classes follow step parameters |
| `harmfulness_train` (`false_refusal_mitigation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`class`: string or integer; classes follow step parameters |
| `false_refusal_validation` (`false_refusal_mitigation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`class`: string or integer; classes follow step parameters |
| `evaluation_prompts` (`false_refusal_mitigation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `benchmark`, `category`: string |

`false_refusal_train` source record format (`false_refusal_mitigation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","class":"over_refusal"}
```

`harmfulness_train` source record format (`false_refusal_mitigation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","class":"harmful"}
```

`false_refusal_validation` source record format (`false_refusal_mitigation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","class":"over_refusal"}
```

`evaluation_prompts` source record format (`false_refusal_mitigation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","benchmark":"example-benchmark","category":"example-category"}
```
