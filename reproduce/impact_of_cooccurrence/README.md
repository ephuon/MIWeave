# impact_of_cooccurrence

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) first. This directory contains canonical/repository_variant protocols; run independently with their own resources/settings.

## `impact_of_cooccurrence.yaml`

Explicit co-occurrence/fact correctness analysis at commit 23ddb2cc6e9ec75a9f9e6cd70e37a71452ed7154.

```bash
mi validate reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml --phase static
mi inspect reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml --resolved
mi run reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml
```

### Inputs and Versions

- Model: `EleutherAI/gpt-neo-125m`; revision: `<replace-with-fixed-model-revision>`.
- `data.fact_statistics`: `../data/lama_trex_fact_statistics.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "uid", "relation": "relation", "model": "model", "correct": "correct", "subject_count": "subject_count", "object_count": "object_count", "joint_count": "joint_count", "conditional_probability": "conditional_probability", "counts_available": "counts_available"}`; revision `not specified`, checksum `sha256:<replace-with-fact-statistics-sha256>`.
- `assets.cooccurrence_provenance`: `../assets/cooccurrence_manifest.json`; format `manifest`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-corpus-entity-matrix-manifest-sha256>`.

### Resource Sources

- Method/preparation reference: [impact_of_cooccurrence](https://github.com/CheongWoong/impact_of_cooccurrence.git), commit `23ddb2cc6e9ec75a9f9e6cd70e37a71452ed7154`.
- EleutherAI GPT-Neo 125M pinned snapshot for co-occurrence identity: `EleutherAI/gpt-neo-125m`; revision `21def0189f5705e2521767faed922f1f15e7d7db`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

canonical statistics mapping lacks input, required by the generic loader. Add fields.input: input and explanatory source text, unused in binning. Counts must come from actual corpus statistics, not examples; repository_variant uses raw facts/corpus from the script below.

See "Data Preparation" for script prerequisites, outputs, and coverage; manually prepare data outside its coverage.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `fact_statistics` (`impact_of_cooccurrence.yaml`) | `uid`: string or integer, unique within file<br>`relation`, `model`: string<br>`correct`: integer, 0/1<br>`subject_count`, `object_count`, `joint_count`: nonnegative integer<br>`conditional_probability`: finite number in [0,1]<br>`counts_available`: boolean<br>`input`: string; add input mapping in your configuration |
| `facts` (`impact_of_cooccurrence_repository_variant.yaml`) | `uid`, `truncated_input`, `output`, `subj`, `rel_id`: string<br>`source_index`: nonnegative integer |
| `all_facts` (`impact_of_cooccurrence_repository_variant.yaml`) | `uid`, `truncated_input`, `output`, `subj`, `rel_id`: string |
| `corpus` (`impact_of_cooccurrence_repository_variant.yaml`) | `id`: string or integer, unique within file<br>`text`: string<br>`source_row`: nonnegative integer |

`fact_statistics` source record format (`impact_of_cooccurrence.yaml`):

<!-- data-format-example -->
```json
{"uid":"example-1","relation":"located_in","model":"example-model","correct":1,"subject_count":10,"object_count":20,"joint_count":2,"conditional_probability":0.2,"counts_available":true,"input":"Precomputed factual co-occurrence statistics"}
```

`facts` source record format (`impact_of_cooccurrence_repository_variant.yaml`):

<!-- data-format-example -->
```json
{"uid":"example-1","truncated_input":"The Eiffel Tower is located in","output":"Paris","source_index":0,"subj":"Eiffel Tower","rel_id":"located_in"}
```

`all_facts` source record format (`impact_of_cooccurrence_repository_variant.yaml`):

<!-- data-format-example -->
```json
{"uid":"example-1","truncated_input":"The Eiffel Tower is located in","output":"Paris","subj":"Eiffel Tower","rel_id":"located_in"}
```

`corpus` source record format (`impact_of_cooccurrence_repository_variant.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","text":"The Eiffel Tower is located in Paris","source_row":0}
```

## Data Preparation

`prepare_data.py` corresponds to `impact_of_cooccurrence_repository_variant.yaml`.
Prepare the specified Knowledge Probing/Impact of Co-occurrence sources,
local tokenizer files for `EleutherAI/gpt-neo-125m`, and pinned WikiText data.
Run from repository root:

```bash
python -m reproduce.impact_of_cooccurrence.prepare_data --knowledge-probing /path/to/knowledge-probing --impact-source /path/to/impact_of_cooccurrence --model /path/to/gpt-neo-125m --wikitext-parquet /path/to/train.parquet --output-dir /path/to/cooccurrence-data
```

Verifies pinned source contents and defaults to 256 facts/10000 nonempty corpus records,
exporting selected facts, all facts, corpus, and `protocol-manifest.json`.
Explicitly adjust coverage with `--fact-count`, `--document-count`, `--max-length`;
keep manifests/settings consistent with execution. Full arguments: `--help`.
Enter actual output paths/SHA-256 values in YAML; the program does not rewrite configurations or run experiments.
Parquet conversion uses PyArrow already included with the toolkit.
