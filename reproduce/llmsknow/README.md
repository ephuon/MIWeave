# llmsknow

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `llmsknow.yaml`

Fixed-split correctness probing and sampled-answer selection at commit bee3ec5787e72f09ec1603e50e9b64c41fbc6f23.

```bash
mi validate reproduce/llmsknow/llmsknow.yaml --phase static
mi inspect reproduce/llmsknow/llmsknow.yaml --resolved
mi run reproduce/llmsknow/llmsknow.yaml
```

### Inputs and Versions

- Model: `mistralai/Mistral-7B-Instruct-v0.2`; revision: `<replace-with-fixed-model-revision>`.
- `data.probe_records`: `../data/llmsknow_probe_records.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "candidate_id", "input": "prompt_and_answer", "correctness": "correctness", "answer_span": "answer_span", "split": "split", "question_id": "question_id", "sample_id": "sample_id", "valid_exact_answer": "valid_exact_answer"}`; revision `not specified`, checksum `sha256:<replace-with-probe-records-sha256>`.
- `data.probe_candidates`: `../data/llmsknow_probe_candidates.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "candidate_id", "input": "prompt_and_answer", "correctness": "correctness", "answer_span": "answer_span", "split": "split", "question_id": "question_id", "sample_id": "sample_id", "valid_exact_answer": "valid_exact_answer"}`; revision `not specified`, checksum `sha256:<replace-with-probe-candidates-sha256>`.

`probe_candidates` must be the actual evaluation-record subset producing predictions, preserving order/full fields,
including `answer_span`, with identical field/group mappings to `probe_records`.
Probe predictions record this subset's fingerprint, ID order, and per-record content digests; complete training-data
provenance is retained separately. Selection strictly compares prediction domain/candidates; equal IDs alone cannot
justify changed text/labels/spans. Update checksums after resource changes.

### Resource Sources

- Method/preparation reference: [llmsknow](https://github.com/technion-cs-nlp/LLMsKnow.git), commit `bee3ec5787e72f09ec1603e50e9b64c41fbc6f23`.
- Mistral 7B Instruct v0.2 pinned snapshot for LLMsKnow: `mistralai/Mistral-7B-Instruct-v0.2`; revision `63a8b081895390a26e140280378bc85ec8bce07a`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Full probe_records uses train/validation/test. probe_candidates retains only actual validation/test prediction records with unchanged content/mappings/order; correctness is 0/1 and sample_id identifies question candidates.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `probe_records` (`llmsknow.yaml`) | `candidate_id`: string or integer, unique within file<br>`prompt_and_answer`, `split`, `question_id`: string<br>`correctness`: integer, 0/1<br>`answer_span`: [integer, integer], half-open token span<br>`sample_id`: nonnegative integer<br>`valid_exact_answer`: boolean |
| `probe_candidates` (`llmsknow.yaml`) | `candidate_id`: string or integer, unique within file<br>`prompt_and_answer`, `split`, `question_id`: string<br>`correctness`: integer, 0/1<br>`answer_span`: [integer, integer], half-open token span<br>`sample_id`: nonnegative integer<br>`valid_exact_answer`: boolean |

`probe_records` source record format (`llmsknow.yaml`):

<!-- data-format-example -->
```json
{"candidate_id":"example-1","prompt_and_answer":"The Eiffel Tower is located in","correctness":1,"answer_span":[0,1],"split":"validation","question_id":"question-1","sample_id":0,"valid_exact_answer":true}
```

`probe_candidates` source record format (`llmsknow.yaml`):

<!-- data-format-example -->
```json
{"candidate_id":"example-1","prompt_and_answer":"The Eiffel Tower is located in","correctness":1,"answer_span":[0,1],"split":"validation","question_id":"question-1","sample_id":0,"valid_exact_answer":true}
```
