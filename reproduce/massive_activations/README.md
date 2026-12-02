# massive_activations

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `massive_activations.yaml`

Reproduce fixed repository commit 6521c05efd2c22460e8486471c8ef511ebd8c067 exp1-exp4 LLM paths.

```bash
mi validate reproduce/massive_activations/massive_activations.yaml --phase static
mi inspect reproduce/massive_activations/massive_activations.yaml --resolved
mi run reproduce/massive_activations/massive_activations.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.short_prompt`: `../data/massive_activations_short_prompt.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "input"}`; revision `not specified`, checksum `sha256:<replace-with-short-prompt-sha256>`.
- `data.redpajama_sequences`: `../data/redpajama_100x4096.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "tokens"}`; revision `not specified`, checksum `sha256:<replace-with-redpajama-sha256>`.
- `data.wikitext`: `../data/wikitext_test.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "text"}`; revision `not specified`, checksum `sha256:<replace-with-wikitext-sha256>`.
- `data.mmlu_prompt`: `../data/mmlu_attention_prompt.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt"}`; revision `not specified`, checksum `sha256:<replace-with-mmlu-prompt-sha256>`.
- `assets.llama2_7b_massive_replacements`: `../assets/llama2_7b_massive_replacements.json`; format `ActivationReplacementSet`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-replacement-set-sha256>`.

### Resource Sources

- Method/preparation reference: [massive_activations](https://github.com/locuslab/massive-activations.git), commit `6521c05efd2c22460e8486471c8ef511ebd8c067`.
- Meta Llama 2 7B base, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-hf`; model identity revision `01c7f73d771dfac7d292323805ebc428287df4f9`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

redpajama_sequences tokens maps to ordinary input text. For integer IDs, explicitly map input_ids; a tokens column is not automatically ID input. Replacement assets must match model/layer/feature coordinates.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `short_prompt` (`massive_activations.yaml`) | `id`: string or integer, unique within file<br>`input`: string |
| `redpajama_sequences` (`massive_activations.yaml`) | `id`: string or integer, unique within file<br>`tokens`: string |
| `wikitext` (`massive_activations.yaml`) | `id`: string or integer, unique within file<br>`text`: string |
| `mmlu_prompt` (`massive_activations.yaml`) | `id`: string or integer, unique within file<br>`prompt`: string |

`short_prompt` source record format (`massive_activations.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","input":"The Eiffel Tower is located in"}
```

`redpajama_sequences` source record format (`massive_activations.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","tokens":"The Eiffel Tower is located in"}
```

`wikitext` source record format (`massive_activations.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","text":"The Eiffel Tower is located in"}
```

`mmlu_prompt` source record format (`massive_activations.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in"}
```
