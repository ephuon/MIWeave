# pyreft_loreft

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `pyreft_loreft.yaml`

Reproduce paper LoReFT training and prompt-only inference at fixed repository commit dafd0995a366d7b47160a337dcc388eda7431821.

```bash
mi validate reproduce/pyreft_loreft/pyreft_loreft.yaml --phase static
mi inspect reproduce/pyreft_loreft/pyreft_loreft.yaml --resolved
mi run reproduce/pyreft_loreft/pyreft_loreft.yaml
```

### Inputs and Versions

- Model: `<replace-with-paper-base-model-source>`; revision: `<replace-with-fixed-model-revision>`.
- `data.instruction_train`: `../data/pyreft_instruction_train.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt_and_completion", "target": "completion", "prompt_span": "prompt_span", "task": "task"}`; revision `not specified`, checksum `sha256:<replace-with-training-data-sha256>`.
- `data.generation_eval`: `../data/pyreft_generation_eval.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "reference": "reference", "task": "task"}`; revision `not specified`, checksum `sha256:<replace-with-generation-eval-sha256>`.
- `data.scoring_eval`: `../data/pyreft_scoring_eval.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt_and_completion", "prompt_span": "prompt_span", "task": "task"}`; revision `not specified`, checksum `sha256:<replace-with-scoring-eval-sha256>`.

### Resource Sources

- Method/preparation reference: [pyreft](https://github.com/stanfordnlp/pyreft.git), commit `dafd0995a366d7b47160a337dcc388eda7431821`.
- Meta Llama 2 7B base, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-hf`; model identity revision `01c7f73d771dfac7d292323805ebc428287df4f9`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Training input contains prompt+completion with prompt_span covering prompt only; completion is an exact continuation. Generation evaluates prompt-only inputs; teacher-forced files contain full continuations and correct prompt_span.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `instruction_train` (`pyreft_loreft.yaml`) | `id`: string or integer, unique within file<br>`prompt_and_completion`, `completion`, `task`: string<br>`prompt_span`: [integer, integer], half-open token span |
| `generation_eval` (`pyreft_loreft.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `task`: string<br>`reference`: string or nonempty string[] |
| `scoring_eval` (`pyreft_loreft.yaml`) | `id`: string or integer, unique within file<br>`prompt_and_completion`, `task`: string<br>`prompt_span`: [integer, integer], half-open token span |

`instruction_train` source record format (`pyreft_loreft.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","prompt_and_completion":"The Eiffel Tower is located in Paris","completion":" Paris","prompt_span":[0,1],"task":"example-task"}
```

`generation_eval` source record format (`pyreft_loreft.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in","reference":["Paris"],"task":"example-task"}
```

`scoring_eval` source record format (`pyreft_loreft.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","prompt_and_completion":"The Eiffel Tower is located in Paris","prompt_span":[0,1],"task":"example-task"}
```
