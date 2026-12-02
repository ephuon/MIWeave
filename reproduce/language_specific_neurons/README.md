# language_specific_neurons

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `language_specific_neurons.yaml`

Identify LLaMA-2 language-specific neurons with LAPE and measure the multilingual perplexity impact of deactivating each language's neurons.

```bash
mi validate reproduce/language_specific_neurons/language_specific_neurons.yaml --phase static
mi inspect reproduce/language_specific_neurons/language_specific_neurons.yaml --resolved
mi run reproduce/language_specific_neurons/language_specific_neurons.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-hf`; revision: `01c7f73d771dfac7d292323805ebc428287df4f9`.
- `data.identification_corpus`: `../data/language_specific_neurons_identification.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "text", "language": "language"}`; revision `not specified`, checksum `not specified`.
- `data.perplexity_corpus`: `../data/language_specific_neurons_perplexity.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "text", "language": "language"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [language_specific_neurons](https://github.com/RUCAIBox/Language-Specific-Neurons.git), commit `fdeca23acd53d7a4de5ca3f7a1b66ef94d7e19a7`.
- Meta Llama 2 7B base, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-hf`; model identity revision `01c7f73d771dfac7d292323805ebc428287df4f9`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

language matches selection values. Prepare perplexity token budgets and group summaries yourself; score_model currently ignores max_input_tokens_per_group.

See "Data Preparation" for script prerequisites, outputs, and coverage; manually prepare data outside its coverage.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `identification_corpus` (`language_specific_neurons.yaml`) | `id`: string or integer, unique within file<br>`text`, `language`: string |
| `perplexity_corpus` (`language_specific_neurons.yaml`) | `id`: string or integer, unique within file<br>`text`, `language`: string |

## Data and Method Notes

### Language-Specific Neurons Reproduction

`language_specific_neurons.yaml` expresses the paper's core identification–causal-validation experiment:

```text
Corpora in seven languages
→ estimate P(activation > 0) for each MLP neuron
→ compute Language Activation Probability Entropy (LAPE)
→ select language-specific neurons with low entropy and high activation
→ zero each language's specific neurons separately
→ remeasure perplexity across all seven languages
```

## Paper Parameters

Uses paper/official-repository LLaMA-2 settings:

- Language order `en, zh, fr, es, vi, id, ja`;
- activation at `mlp.nonlinearity_output`, LLaMA MLP gate values after SiLU and before up-projection multiplication;
- neuron active when `activation > 0`;
- at most `99,999,744` counted tokens per language;
- filter low-activation neurons using the 95th percentile of all activation probabilities;
- select lowest 1% LAPE across all `layer × neuron` coordinates;
- assign a selected neuron to a language only if its activation probability strictly exceeds the global 95th percentile;
- paper perplexity uses ≤1,000,000 tokens per language; score_model does not crop budgets automatically, so prepare limited corpora and aggregate by language afterward.

`select_lape` is entirely offline and does not rerun models. It emits a `language`-grouped
`Selection`; seven independent `define_intervention` steps then construct zeroing plans.
Separate plans are necessary because the paper compares a matrix of suppressed-neuron language × evaluation language,
rather than suppressing every language at once.

## Input Files

### `data/language_specific_neurons_identification.jsonl`

Each row contains at least:

```json
{"id":"en-000001","text":"An English corpus segment.","language":"en"}
```

All seven `language` values must appear. The paper uses approximately 100 million tokens per language; files may split into arbitrary
records, counted by actual valid nonpadding tokens.

### `data/language_specific_neurons_perplexity.jsonl`

Evaluation uses the same format but disjoint Wikipedia texts:

```json
{"id":"zh-eval-000001","text":"一段用于困惑度评测的中文文本。","language":"zh"}
```

To avoid training contamination, the paper uses Wikipedia after September 2022. Retain this date filter
when preparing actual paper resources, recording corpus versions/checksums.

## Output Interpretation

- `activation_frequency.frequency`: `[language, layer, neuron]` activation probabilities;
- `language_specific_neurons.selection`: selected neuron indices per language/layer;
- `baseline_perplexity.scores`: unintervened baseline;
- `perplexity_without_<lang>_neurons.scores`: seven-language results after suppressing `<lang>`-specific neurons.

The key expectation is a diagonal perplexity-change matrix: suppressing language-specific neurons should primarily
harm that language, not all languages equally. Golden/smoke tests verify workflows/numerical invariants only;
paper-scale effect reproduction depends on real models, corpora, and sufficient tokens.

## Coverage Boundaries

Canonical YAML covers LAPE identification and the main perplexity causal experiment. The paper additionally reports:

- open generation on multilingual Vicuna questions;
- GPT-4 generation-quality evaluation;
- target-language neuron enhancement and joint source suppression/target enhancement for steering;
- extensions to BLOOM, Mistral, LLaMA-2-chat, and different thresholds.

These are excluded from this YAML. General `define_intervention` expresses zeroing, but setting neurons
to their language-specific mean requires explicit activation-value assets and replacement
semantics; do not disguise it as `scale` or sNeuron-TST contrastive decoding before defining that contract.

## References

- Paper: Tianyi Tang et al., *Language-Specific Neurons: The Key to Multilingual Capabilities in Large Language Models*, ACL 2024 / arXiv:2402.16438v2.
- Official repository: `RUCAIBox/Language-Specific-Neurons`; `activation.py`, `identify.py`, `ppl.py` correspond to activation statistics, LAPE selection, and zeroed-neuron perplexity evaluation.

## Data Preparation

`prepare_data.py` follows method-specific preparation rules; model/tokenizer files must already be local.
Identification/scoring inputs are JSONL with `id`, `text`, `language` per row.
Run from repository root:

```bash
python -m reproduce.language_specific_neurons.prepare_data --model /path/to/model --input /path/to/identification.jsonl --output /path/to/identification-blocks.jsonl --score-input /path/to/perplexity.jsonl --score-output /path/to/perplexity-blocks.jsonl
```

Identification concatenates by language then chunks to model-config length; scoring retains records without cross-record concatenation.
Adds no special tokens and follows the method's valid-position rules.
Produces two new files and prints conversion summaries, checksums, fields, and tokenization settings.
Update your YAML accordingly; the program does not rewrite it and rejects overwrites or identical output paths.
