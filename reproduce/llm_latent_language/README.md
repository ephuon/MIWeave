# llm_latent_language

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `llm_latent_language.yaml`

Reproduce layerwise vocabulary projection at fixed repository commit d0e4f292f204d69bf9bc51cbe35e73e4f66e896f.

```bash
mi validate reproduce/llm_latent_language/llm_latent_language.yaml --phase static
mi inspect reproduce/llm_latent_language/llm_latent_language.yaml --resolved
mi run reproduce/llm_latent_language/llm_latent_language.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.translation_and_cloze`: `../data/llm_latent_language_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "task": "task", "language": "language", "english_token_ids": "english_token_ids", "target_token_ids": "target_token_ids"}`; revision `not specified`, checksum `sha256:<replace-with-prompt-data-sha256>`.

### Resource Sources

- Method/preparation reference: [llm_latent_language](https://github.com/epfl-dlab/llm-latent-language.git), commit `d0e4f292f204d69bf9bc51cbe35e73e4f66e896f`.
- Meta Llama 2 7B base, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-hf`; model identity revision `01c7f73d771dfac7d292323805ebc428287df4f9`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Generate English/target-language candidate IDs using the same pinned tokenizer; do not put answer strings into token-ID arrays.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `translation_and_cloze` (`llm_latent_language.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `task`, `language`: string<br>`english_token_ids`, `target_token_ids`: nonempty nonnegative integer[] in runtime vocabulary |

`translation_and_cloze` source record format (`llm_latent_language.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in","task":"example-task","language":"en","english_token_ids":[1],"target_token_ids":[2]}
```
