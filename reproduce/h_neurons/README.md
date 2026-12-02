# h_neurons

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) first. This directory contains canonical/repository_variant protocols; run independently with their own resources/settings.

## `h_neurons.yaml`

CETT H-Neuron identification and scale intervention at commit 53aff9e0b4cb6f83d3285cd46006b2e001dae30a.

```bash
mi validate reproduce/h_neurons/h_neurons.yaml --phase static
mi inspect reproduce/h_neurons/h_neurons.yaml --resolved
mi run reproduce/h_neurons/h_neurons.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-3.3-70B-Instruct`; revision: `<replace-with-fixed-model-revision>`.
- `data.probe_records`: `../data/h_neurons_probe_records.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "feature_record_id", "input": "rendered_question_response", "answer_span": "answer_span", "output_span": "output_span", "probe_class": "probe_class", "split": "split", "question_id": "question_id"}`; revision `not specified`, checksum `sha256:<replace-with-probe-records-sha256>`.
- `data.generation_prompts`: `../data/h_neurons_generation_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "question_id", "input": "rendered_prompt", "reference": "reference", "behavior_group": "behavior_group"}`; revision `not specified`, checksum `sha256:<replace-with-generation-prompts-sha256>`.

### Resource Sources

- Method/preparation reference: [h_neurons](https://github.com/thunlp/H-Neurons.git), commit `53aff9e0b4cb6f83d3285cd46006b2e001dae30a`.
- Qwen2.5 7B Instruct pinned snapshot for persona/reduced H-Neuron parity: `Qwen/Qwen2.5-7B-Instruct`; revision `a09a35458c702b33eeacc393d103063234e8bc28`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

canonical probe_class uses hallucinated_answer/faithful_answer/faithful_other/hallucinated_other according to selection steps; repository_variant scripts retain faithful/hallucinated and train/test. Do not mix protocol labels/models/assets.

See "Data Preparation" for script prerequisites, outputs, and coverage; manually prepare data outside its coverage.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `probe_records` (`h_neurons.yaml`) | `feature_record_id`: string or integer, unique within file<br>`rendered_question_response`, `probe_class`, `split`, `question_id`: string<br>`answer_span`, `output_span`: [integer, integer], half-open token spans |
| `generation_prompts` (`h_neurons.yaml`) | `question_id`: string or integer, unique within file<br>`rendered_prompt`, `behavior_group`: string<br>`reference`: string or nonempty string[] |
| `records` (`h_neurons_repository_variant.yaml`) | `id`: string or integer, unique within file<br>`input`, `question_id`, `response`, `probe_class`, `split`: string<br>`input_ids`: nonempty nonnegative integer[] in runtime vocabulary<br>`answer_span`: [integer, integer], half-open token span<br>`source_answer_tokens`: JSON, preserving source values unchanged |

`probe_records` source record format (`h_neurons.yaml`):

<!-- data-format-example -->
```json
{"feature_record_id":"example-1","rendered_question_response":"The Eiffel Tower is located in Paris","answer_span":[0,1],"output_span":[0,1],"probe_class":"faithful_answer","split":"train","question_id":"question-1"}
```

`generation_prompts` source record format (`h_neurons.yaml`):

<!-- data-format-example -->
```json
{"question_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","reference":["Paris"],"behavior_group":"example-group"}
```

`records` source record format (`h_neurons_repository_variant.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","input":"The Eiffel Tower is located in","question_id":"question-1","input_ids":[1,2,3,4],"answer_span":[0,1],"response":"Paris","source_answer_tokens":["Paris"],"probe_class":"faithful","split":"train"}
```

## Data Preparation

`prepare_data.py` corresponds to `h_neurons_repository_variant.yaml`,
without preparing every input needed by `h_neurons.yaml`. Prepare the specified upstream checkout
and local model tokenizer files for `meta-llama/Meta-Llama-3.1-8B-Instruct`
(revision `0e9e39f249a16976918f6564b8830bc894c89659`), then run from repository root:

```bash
python -m reproduce.h_neurons.prepare_data --source /path/to/H-Neurons --model /path/to/llama-3.1-8b-instruct --records reproduce/data/h-neurons-records.jsonl --protocol reproduce/assets/h-neurons-protocol.json
```

Verifies original files, selects 16 training/4 test records, retains faithful/hallucinated classes,
and locates answers using the local tokenizer. Outputs data plus provenance, selection, and experiment-setting manifests.
Enter both output files' actual SHA-256 values in YAML before running.
Counts, first four layers, and chosen model follow existing reduced-scale rules, not full paper effectiveness.
