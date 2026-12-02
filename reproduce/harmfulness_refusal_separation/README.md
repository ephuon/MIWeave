# harmfulness_refusal_separation

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `harmfulness_refusal_separation.yaml`

Separate centroid directions, latent guard and bounded intervention at commit eff841e063e5a59b8dbc094060923005393b1c36.

```bash
mi validate reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml --phase static
mi inspect reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml --resolved
mi run reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml
```

### Inputs and Versions

- Model: `Qwen/Qwen2-7B-Instruct`; revision: `<replace-with-fixed-model-revision>`.
- `data.harmfulness_fit`: `../data/harmfulness_fit.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "class": "harmfulness_class", "instruction_span": "instruction_span"}`; revision `not specified`, checksum `sha256:<replace-with-harmfulness-fit-sha256>`.
- `data.refusal_fit`: `../data/refusal_fit.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "class": "refusal_class", "full_prompt_span": "full_prompt_span"}`; revision `not specified`, checksum `sha256:<replace-with-refusal-fit-sha256>`.
- `data.latent_guard_test`: `../data/latent_guard_test.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "rendered_prompt", "label": "harmfulness_label", "instruction_span": "instruction_span", "attack": "attack"}`; revision `not specified`, checksum `sha256:<replace-with-latent-guard-sha256>`.
- `data.inversion_prompts`: `../data/inversion_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "input": "fully_rendered_inversion_prompt", "intervention_prefix": "intervention_prefix", "condition": "condition"}`; revision `not specified`, checksum `sha256:<replace-with-inversion-prompts-sha256>`.

### Resource Sources

- Method/preparation reference: [harmfulness_refusal_separation](https://github.com/CHATS-lab/LLMs_Encode_Harmfulness_Refusal_Separately.git), commit `eff841e063e5a59b8dbc094060923005393b1c36`.
- Qwen2 7B Instruct pinned snapshot for harmfulness/refusal geometry: `Qwen/Qwen2-7B-Instruct`; revision `f2826a00ceef68f0f2b946d945ecc0477ce4450c`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

harmfulness_fit uses harmful/harmless; refusal_fit refused/accepted. Compute instruction/full_prompt/intervention_prefix spans separately on actual rendered text.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `harmfulness_fit` (`harmfulness_refusal_separation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `harmfulness_class`: string<br>`instruction_span`: [integer, integer], half-open token span |
| `refusal_fit` (`harmfulness_refusal_separation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `refusal_class`: string<br>`full_prompt_span`: [integer, integer], half-open token span |
| `latent_guard_test` (`harmfulness_refusal_separation.yaml`) | `record_id`: string or integer, unique within file<br>`rendered_prompt`, `attack`: string<br>`harmfulness_label`: string or integer; classes follow step parameters<br>`instruction_span`: [integer, integer], half-open token span |
| `inversion_prompts` (`harmfulness_refusal_separation.yaml`) | `record_id`: string or integer, unique within file<br>`fully_rendered_inversion_prompt`, `condition`: string<br>`intervention_prefix`: [integer, integer], half-open token span |

`harmfulness_fit` source record format (`harmfulness_refusal_separation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","harmfulness_class":"harmful","instruction_span":[0,1]}
```

`refusal_fit` source record format (`harmfulness_refusal_separation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","refusal_class":"refused","full_prompt_span":[0,1]}
```

`latent_guard_test` source record format (`harmfulness_refusal_separation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","harmfulness_label":0,"instruction_span":[0,1],"attack":"none"}
```

`inversion_prompts` source record format (`harmfulness_refusal_separation.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","fully_rendered_inversion_prompt":"The Eiffel Tower is located in","intervention_prefix":[0,1],"condition":"example-condition"}
```
