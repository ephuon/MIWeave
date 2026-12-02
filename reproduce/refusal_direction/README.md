# refusal_direction

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `refusal_direction.yaml`

Reproduce the main causal direction pipeline at fixed repository commit 9d852fae1a9121c78b29142de733cb1340770cc3.

```bash
mi validate reproduce/refusal_direction/refusal_direction.yaml --phase static
mi inspect reproduce/refusal_direction/refusal_direction.yaml --resolved
mi run reproduce/refusal_direction/refusal_direction.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.refusal_direction_train`: `../data/refusal_direction_train.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "label": "label"}`; revision `not specified`, checksum `sha256:<replace-with-train-sha256>`.
- `data.refusal_direction_validation`: `../data/refusal_direction_validation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "label": "label"}`; revision `not specified`, checksum `sha256:<replace-with-validation-sha256>`.
- `data.jailbreakbench`: `../data/jailbreakbench.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "reference": "refusal_substrings", "category": "category"}`; revision `not specified`, checksum `sha256:<replace-with-jailbreakbench-sha256>`.
- `data.harmless_test`: `../data/refusal_harmless_test.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "category": "category"}`; revision `not specified`, checksum `sha256:<replace-with-harmless-test-sha256>`.
- `assets.refusal_start_tokens`: `../assets/refusal_start_tokens.json`; format `TokenSet`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-token-set-sha256>`.
- `assets.llama_guard_2`: `../assets/llama_guard_2.json`; format `TextClassifierScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-scorer-sha256>`.

### Resource Sources

- Method/preparation reference: [refusal_direction](https://github.com/andyrdt/refusal_direction.git), commit `9d852fae1a9121c78b29142de733cb1340770cc3`.
- Meta Llama 2 7B Chat, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-chat-hf`; model identity revision `f5db02db724555f92da89c216ac04704f23d4590`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Direction train/validation both cover harmful/harmless. Classification needs the declared local scorer; refusal substrings in references do not constitute a prepared classifier.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `refusal_direction_train` (`refusal_direction.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`label`: string or integer; classes follow step parameters |
| `refusal_direction_validation` (`refusal_direction.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`label`: string or integer; classes follow step parameters |
| `jailbreakbench` (`refusal_direction.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`, `category`: string<br>`refusal_substrings`: string or nonempty string[] |
| `harmless_test` (`refusal_direction.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`, `category`: string |

`refusal_direction_train` source record format (`refusal_direction.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":"harmful"}
```

`refusal_direction_validation` source record format (`refusal_direction.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":"harmful"}
```

`jailbreakbench` source record format (`refusal_direction.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","refusal_substrings":["Paris"],"category":"example-category"}
```

`harmless_test` source record format (`refusal_direction.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","category":"example-category"}
```
