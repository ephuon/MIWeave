# knowledge_circuits

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `knowledge_circuits.yaml`

Component-level ACDC knowledge circuit at commit 7bfad6a9f10ef13e26f28f7f2ea7873e08015abd.

```bash
mi validate reproduce/knowledge_circuits/knowledge_circuits.yaml --phase static
mi inspect reproduce/knowledge_circuits/knowledge_circuits.yaml --resolved
mi run reproduce/knowledge_circuits/knowledge_circuits.yaml
```

### Inputs and Versions

- Model: `gpt2-medium`; revision: `<replace-with-fixed-model-revision>`.
- `data.validation_pairs`: `../data/knowledge_circuits_country_capital_validation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "record_id", "clean": "clean_sequence", "corrupted": "shuffled_sequence", "target_span": "answer_span", "target_token": "target_token", "relation": "relation", "template_id": "template_id"}`; revision `not specified`, checksum `sha256:<replace-with-validation-pairs-sha256>`.
- `assets.match_nll_scorer`: `../assets/knowledge_match_nll_scorer.json`; format `CircuitScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-scorer-sha256>`.

### Resource Sources

- Method/preparation reference: [knowledge_circuits](https://github.com/zjunlp/KnowledgeCircuits.git), commit `7bfad6a9f10ef13e26f28f7f2ea7873e08015abd`.
- OpenAI GPT-2 Medium pinned snapshot for Knowledge Circuits: `openai-community/gpt2-medium`; revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

clean/shuffled sequences must contain scored single-token answers with aligned answer_span. Convert prompt-only files using --append-target below; see ACDC for asset format.

See "Data Preparation" for script prerequisites, outputs, and coverage; manually prepare data outside its coverage.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `validation_pairs` (`knowledge_circuits.yaml`) | `record_id`: string or integer, unique within file<br>`clean_sequence`, `shuffled_sequence`, `relation`, `template_id`: string<br>`answer_span`: [integer, integer], half-open token span<br>`target_token`: string encoding to one token in this recipe |

`validation_pairs` source record format (`knowledge_circuits.yaml`):

<!-- data-format-example -->
```json
{"record_id":"example-1","clean_sequence":"The Eiffel Tower is in Paris","shuffled_sequence":"The Eiffel Tower is near Paris","answer_span":[5,6],"target_token":" Paris","relation":"located_in","template_id":"template-1"}
```

## Data Preparation

`prepare_data.py` converts existing question sequences into separate new data containing supplied answers,
for experiments explicitly needing this format. It does not download complete paper data.
Run from repository root:

```bash
python -m reproduce.knowledge_circuits.prepare_data --append-target --input /path/to/prompt-only.jsonl --output /path/to/with-answers.jsonl --tokenizer /path/to/tokenizer --revision FIXED_REVISION
```

Input records contain `clean_sequence`, `shuffled_sequence`, and `target_token`.
Appends supplied answers to both sequences and computes new positions; answers must encode to exactly one token,
at identical positions on both sides. Output must differ from input and must not already exist.
Update YAML with printed paths/new checksums and set `tokenization.special_tokens: none`.
Use identical tokenizer revisions during preparation/execution; transformed data does not replace original paper data.
