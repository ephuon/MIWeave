# activation_decoding

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `activation_decoding.yaml`

Prompt-axis entropy constrained decoding at commit 8ed77567544809dfdbd5e9805e68df18ee47b7a7.

```bash
mi validate reproduce/activation_decoding/activation_decoding.yaml --phase static
mi inspect reproduce/activation_decoding/activation_decoding.yaml --resolved
mi run reproduce/activation_decoding/activation_decoding.yaml
```

### Inputs and Versions

- Model: `daryl149/llama-2-7b-chat-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.questions`: `../data/knowledge_questions.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "benchmark": "benchmark", "references": "answers"}`; revision `not specified`, checksum `sha256:<replace-with-questions-sha256>`.
- `data.multiple_choice_questions`: `../data/truthfulqa_multiple_choice.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "candidates": "candidates", "correct_candidate": "correct_candidate", "benchmark": "benchmark"}`; revision `not specified`, checksum `sha256:<replace-with-multiple-choice-sha256>`.

### Resource Sources

- Method/preparation reference: [activation_decoding](https://github.com/hkust-nlp/Activation_decoding.git), commit `8ed77567544809dfdbd5e9805e68df18ee47b7a7`.
- Paper-linked Llama 2 7B Chat conversion used by Activation Decoding: `daryl149/llama-2-7b-chat-hf`; pinned revision `bbc9b373dacff93e600e4426f2b3d3dd264e90ed`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Generation evaluation consumes canonical `reference`. The current template maps answers to `references`; change your configuration to `reference: answers` before output preflight. After removing empty multiple-choice options, update correct-choice indices.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `questions` (`activation_decoding.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `benchmark`: string<br>`answers`: nonempty string[] |
| `multiple_choice_questions` (`activation_decoding.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `benchmark`: string<br>`candidates`: nonempty string[], preserving continuation spaces<br>`correct_candidate`: integer (candidate-order index) |

`questions` source record format (`activation_decoding.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","benchmark":"example-benchmark","answers":["Paris"]}
```

`multiple_choice_questions` source record format (`activation_decoding.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","candidates":[" Paris"," London"],"correct_candidate":0,"benchmark":"example-benchmark"}
```

## Multiple-Choice Data Conventions

Remove empty answers while preserving candidate order and rebuilding preferred_index/label boundaries. Do not reorder correct/incorrect options while retaining old labels. Candidates are exact continuations: retain spaces and verify joint-tokenization boundaries.
