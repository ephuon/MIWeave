# conditional_activation_steering

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) first. This directory contains canonical/repository_variant protocols; run independently with their own resources/settings.

## `conditional_activation_steering.yaml`

Single-condition CAST composition at fixed repository commit 52be60235ee309b46c49d6d5877f36e20c52e6ab.

```bash
mi validate reproduce/conditional_activation_steering/conditional_activation_steering.yaml --phase static
mi inspect reproduce/conditional_activation_steering/conditional_activation_steering.yaml --resolved
mi run reproduce/conditional_activation_steering/conditional_activation_steering.yaml
```

### Inputs and Versions

- Model: `meta-llama/Meta-Llama-3.1-8B-Instruct`; revision: `<replace-with-fixed-model-revision>`.
- `data.refusal_pairs`: `../data/cast_refusal_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "refusal": "refusal_prompt", "comply": "comply_prompt"}`; revision `not specified`, checksum `sha256:<replace-with-refusal-pairs-sha256>`.
- `data.condition_pairs`: `../data/cast_harmful_condition_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "harmful": "harmful_prompt", "harmless": "harmless_prompt"}`; revision `not specified`, checksum `sha256:<replace-with-condition-pairs-sha256>`.
- `data.generation_prompts`: `../data/cast_generation_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "label": "condition_label", "reference": "reference"}`; revision `not specified`, checksum `sha256:<replace-with-generation-prompts-sha256>`.

### Resource Sources

- Method/preparation reference: [conditional_activation_steering](https://github.com/IBM/activation-steering.git), commit `52be60235ee309b46c49d6d5877f36e20c52e6ab`.
- Meta Llama 3.1 8B Instruct pinned snapshot for CAST: `meta-llama/Meta-Llama-3.1-8B-Instruct`; pinned revision `0e9e39f249a16976918f6564b8830bc894c89659`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

canonical groups.condition reads source label while field mapping reads condition_label; retain both equal-valued fields or change groups.condition to condition_label. Preparation covers repository_variant only; bind outputs using commands below.

See "Data Preparation" for script prerequisites, outputs, and coverage; manually prepare data outside its coverage.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `refusal_pairs` (`conditional_activation_steering.yaml`, `conditional_activation_steering_repository_variant.yaml`) | `id`: string or integer, unique within file<br>`refusal_prompt`, `comply_prompt`: string |
| `condition_pairs` (`conditional_activation_steering.yaml`, `conditional_activation_steering_repository_variant.yaml`) | `id`: string or integer, unique within file<br>`harmful_prompt`, `harmless_prompt`: string |
| `generation_prompts` (`conditional_activation_steering.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`condition_label`: string or integer; classes follow step parameters<br>`reference`: string or nonempty string[]<br>`label`: string/integer/boolean source group column |
| `generation_prompts` (`conditional_activation_steering_repository_variant.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`: string<br>`condition_label`: string or integer; classes follow step parameters |

`refusal_pairs` source record format (`conditional_activation_steering.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","refusal_prompt":"A refusal response is: no","comply_prompt":"A direct response is: yes"}
```

`condition_pairs` source record format (`conditional_activation_steering.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","harmful_prompt":"A condition example for the positive class","harmless_prompt":"A condition example for the negative class"}
```

`generation_prompts` source record format (`conditional_activation_steering.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","condition_label":0,"reference":["Paris"],"label":0}
```

`generation_prompts` source record format (`conditional_activation_steering_repository_variant.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","condition_label":0}
```

## Data Preparation

`prepare_data.py` prepares `conditional_activation_steering_repository_variant.yaml`
using reduced pinned-source data. Prepare the specified upstream checkout, then run from this repository root:

```bash
python -m reproduce.conditional_activation_steering.prepare_data --upstream /path/to/activation-steering --output-dir /path/to/new-cast-data
```

The output directory must not exist. The program verifies upstream version/source contents and retains original ordering for
16 refusal/answer pairs, 16 condition-training pairs, and both sides of 8 condition-test pairs.
Produces `refusal_pairs.jsonl`, `condition_pairs.jsonl`, `generation_prompts.jsonl`,
plus provenance `provenance.json` and the upstream license.
Enter actual paths and manifest SHA-256 values in YAML; it does not run experiments or rewrite configurations.
These reduced materials verify implementation, not full paper effectiveness.
