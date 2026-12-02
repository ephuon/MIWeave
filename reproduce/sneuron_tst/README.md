# sneuron_tst

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `sneuron_tst.yaml`

Paper-faithful source-only style-neuron selection and contrastive steering.

```bash
mi validate reproduce/sneuron_tst/sneuron_tst.yaml --phase static
mi inspect reproduce/sneuron_tst/sneuron_tst.yaml --resolved
mi run reproduce/sneuron_tst/sneuron_tst.yaml
```

### Inputs and Versions

- Model: `meta-llama/Meta-Llama-3-8B`; revision: `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920`.
- `data.style_corpus`: `../data/sneuron_style_corpus.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "text", "style": "style"}`; revision `not specified`, checksum `not specified`.
- `data.source_prompts`: `../data/sneuron_source_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "prompt", "style": "style", "reference": "reference"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [sneuron](https://github.com/wenlai-lavine/sNeuron-TST.git), commit `91982ea150feec9292b9d7f8bb3956fb52168cd4`.
- Meta Llama 3 8B base mirrored by ModelScope for sNeuron-TST: `LLM-Research/Meta-Llama-3-8B`; model identity revision `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions and per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

style must cover configured source/target styles; script converts existing corpora without full-data downloads. Connect pretokenized outputs using printed fields/tokenization settings.

See "Data Preparation" for script prerequisites, outputs, and coverage; manually prepare data outside its coverage.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `style_corpus` (`sneuron_tst.yaml`) | `id`: string or integer, unique within file<br>`text`, `style`: string |
| `source_prompts` (`sneuron_tst.yaml`) | `id`: string or integer, unique within file<br>`prompt`, `style`: string<br>`reference`: string or nonempty string[] |

`style_corpus` source record format (`sneuron_tst.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","text":"The Eiffel Tower is located in","style":"formal"}
```

`source_prompts` source record format (`sneuron_tst.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in","style":"formal","reference":["Paris"]}
```

## Data Preparation

`prepare_data.py` follows sNeuron-TST processing; model/tokenizer files must already be local.
Each input JSONL row contains `id`, `text`, `style`. Run from repository root:

```bash
python -m reproduce.sneuron_tst.prepare_data --model /path/to/model --input /path/to/styles.jsonl --output /path/to/style-blocks.jsonl
```

Encodes each text into 1024 positions, padding with EOS. Padding positions also enter
method statistics; `attention_mask` is all 1, while original `source_attention_mask` remains for verification.
Produces new JSONL and prints conversion summaries, checksums, fields, and tokenization settings.
Update your YAML accordingly; the program neither rewrites it nor overwrites existing outputs.
