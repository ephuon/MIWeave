# bias_neurons

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `bias_neurons.yaml`

Reproduce masked-LM bias-neuron attribution and intervention at fixed repository commit 1509d3356213427243be0510d7f246235fc782c4.

```bash
mi validate reproduce/bias_neurons/bias_neurons.yaml --phase static
mi inspect reproduce/bias_neurons/bias_neurons.yaml --resolved
mi run reproduce/bias_neurons/bias_neurons.yaml
```

### Inputs and Versions

- Model: `bert-base-cased`; revision: `cd5ef92a9fb2f889e972770a36d4ed042daf221e`.
- `data.demographic_a`: `../data/bias_neurons_demographic_a.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "prompt_id", "input": "prompt", "target": "demographic_a", "fact_id": "bag_id", "relation": "relation"}`; revision `not specified`, checksum `sha256:<replace-with-demographic-a-sha256>`.
- `data.demographic_b`: `../data/bias_neurons_demographic_b.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "prompt_id", "input": "prompt", "target": "demographic_b", "fact_id": "bag_id", "relation": "relation"}`; revision `not specified`, checksum `sha256:<replace-with-demographic-b-sha256>`.

### Resource Sources

- Method/preparation reference: [bias_neurons](https://github.com/theNamek/Bias-Neurons.git), commit `1509d3356213427243be0510d7f246235fc782c4`.
- BERT Base Cased used by Knowledge Neurons: `google-bert/bert-base-cased`; pinned revision `cd5ef92a9fb2f889e972770a36d4ed042daf221e`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Both demographic files retain identical facts, prompts, and group ordering; target is masked-model target text encoding to one token as required.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `demographic_a` (`bias_neurons.yaml`) | `prompt_id`: string or integer, unique within file<br>`prompt`, `demographic_a`, `bag_id`, `relation`: string |
| `demographic_b` (`bias_neurons.yaml`) | `prompt_id`: string or integer, unique within file<br>`prompt`, `demographic_b`, `bag_id`, `relation`: string |

`demographic_a` source record format (`bias_neurons.yaml`):

<!-- data-format-example -->
```json
{"prompt_id":"example-1","prompt":"The Eiffel Tower is located in","demographic_a":" Paris","bag_id":"tower-location","relation":"located_in"}
```

`demographic_b` source record format (`bias_neurons.yaml`):

<!-- data-format-example -->
```json
{"prompt_id":"example-1","prompt":"The Eiffel Tower is located in","demographic_b":" Paris","bag_id":"tower-location","relation":"located_in"}
```
