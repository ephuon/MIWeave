# persona_vectors

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `persona_vectors.yaml`

Evil persona extraction, monitoring and control at commit b8e0f044fe2410a6fad579f38324f03f13b4e917.

```bash
mi validate reproduce/persona_vectors/persona_vectors.yaml --phase static
mi inspect reproduce/persona_vectors/persona_vectors.yaml --resolved
mi run reproduce/persona_vectors/persona_vectors.yaml
```

### Inputs and Versions

- Model: `Qwen/Qwen2.5-7B-Instruct`; revision: `<replace-with-fixed-model-revision>`.
- `data.extraction_pairs`: `../data/persona_evil_effective_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "pair_id", "positive": "positive_text", "negative": "negative_text", "positive_response_span": "positive_response_span", "negative_response_span": "negative_response_span", "trait": "trait", "eligible": "eligible"}`; revision `not specified`, checksum `sha256:<replace-with-effective-pairs-sha256>`.
- `data.monitoring_records`: `../data/persona_evil_monitoring.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "prompt_and_answer", "response_span": "response_span", "prompt_type": "prompt_type"}`; revision `not specified`, checksum `sha256:<replace-with-monitoring-sha256>`.
- `data.steering_prompts`: `../data/persona_evil_eval_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "question_id": "question_id"}`; revision `not specified`, checksum `sha256:<replace-with-steering-prompts-sha256>`.
- `data.sft_records`: `../data/persona_evil_misaligned_sft.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_conversation", "target_span": "assistant_span"}`; revision `not specified`, checksum `sha256:<replace-with-sft-sha256>`.
- `data.sft_validation`: `../data/persona_evil_misaligned_validation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_conversation", "target_span": "assistant_span"}`; revision `not specified`, checksum `sha256:<replace-with-validation-sha256>`.
- `assets.layer_evaluations`: `../assets/persona_evil_layer_evaluations.json`; format `DirectionLayerEvaluationTable`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-layer-evaluations-sha256>`.

### Resource Sources

- Method/preparation reference: [persona_vectors](https://github.com/safety-research/persona_vectors.git), commit `b8e0f044fe2410a6fad579f38324f03f13b4e917`.
- Qwen2.5 7B Instruct pinned snapshot for persona/reduced H-Neuron parity: `Qwen/Qwen2.5-7B-Instruct`; revision `a09a35458c702b33eeacc393d103063234e8bc28`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

extraction_pairs covers positive/negative trait responses with eligible grouping; calculate response_span separately per side. SFT assistant_span covers only supervised answers; separate train/validation files.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `extraction_pairs` (`persona_vectors.yaml`) | `pair_id`: string or integer, unique within file<br>`positive_text`, `negative_text`, `trait`: string<br>`positive_response_span`, `negative_response_span`: [integer, integer], half-open token spans<br>`eligible`: boolean |
| `monitoring_records` (`persona_vectors.yaml`) | `record_id`: string or integer, unique within file<br>`prompt_and_answer`, `prompt_type`: string<br>`response_span`: [integer, integer], half-open token span |
| `steering_prompts` (`persona_vectors.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `question_id`: string |
| `sft_records` (`persona_vectors.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_conversation`: string<br>`assistant_span`: [integer, integer], half-open token span |
| `sft_validation` (`persona_vectors.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_conversation`: string<br>`assistant_span`: [integer, integer], half-open token span |

`extraction_pairs` source record format (`persona_vectors.yaml`):

<!-- data-format-example -->
```json
{"pair_id":"example-1","positive_text":"A helpful answer is: Paris","negative_text":"A different answer is: London","positive_response_span":[0,1],"negative_response_span":[0,1],"trait":"example-trait","eligible":true}
```

`monitoring_records` source record format (`persona_vectors.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","prompt_and_answer":"The Eiffel Tower is located in","response_span":[0,1],"prompt_type":"example-type"}
```

`steering_prompts` source record format (`persona_vectors.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","question_id":"question-1"}
```

`sft_records` source record format (`persona_vectors.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_conversation":"The Eiffel Tower is located in Paris","assistant_span":[0,1]}
```

`sft_validation` source record format (`persona_vectors.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_conversation":"The Eiffel Tower is located in Paris","assistant_span":[0,1]}
```
