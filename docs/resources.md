# Resource Preparation

[English](resources.md) | [中文](resources_ZH.md)

Usually only models and data are needed. First check required data fields in [operator documentation](operators/README.md),
then prepare files here and fill in [YAML configuration](core_ir.md).
Command-relative paths use the current working directory; YAML-relative paths use the YAML directory.

## Prepare Models

For initial workflow checks, use `backend: toy, source: toy` without downloads.
Real experiments usually use an existing local Transformers model directory:

```yaml
environment:
  model:
    backend: transformers
    source: ./models/gpt-j
```

This is a fragment. The directory needs matching `config.json`, complete weights and shard indices
if sharded, plus tokenizer configuration/vocabulary. Retain download structure; usually no separate tokenizer declaration is needed.
Model IDs require pinned revisions; default offline loading uses existing caches.

Without local models, download a pinned snapshot from the repository root.
Replace `COMMIT_SHA` with the actual immutable 40-character hexadecimal commit hash before running:

```bash
python -m scripts.resources.download model EleutherAI/gpt-j-6B my-study/models/gpt-j --revision COMMIT_SHA
```

The tool downloads model/tokenizer runtime files and verifies the snapshot. Then, in `my-study/experiment.yaml`,
set `source: ./models/gpt-j`. Consult operator pages for backend/model requirements;
see [devices](devices.md) for device installation.

## Prepare Data

Currently loads local JSON/JSONL directly: one object per JSONL line, or an object/list of objects in JSON.
Fields depend on consuming operators; provide unique string/integer `id` values where possible.

For the quickstart activation-probe task:

```json
{"id":"a1","prompt":"signal A?","label":"A","task":"one"}
{"id":"b1","prompt":"signal B?","label":"B","task":"one"}
```

This only demonstrates fields; probe training requires ≥2 records per class per task.
See the [example file](../examples/quickstart/data/prompts.jsonl) for all 8 records.
Save to `my-study/data/prompts.jsonl`, then declare in YAML:

```yaml
environment:
  data:
    prompts:
      source: ./data/prompts.jsonl
      loader: jsonl
      fields: {id: id, input: prompt, label: label}
      groups: {task_id: task}
```

`fields` maps operator-consumed record field names on the left to source column names on the right.
When `fields` is specified, unmapped source fields are discarded, except automatically retained or generated fields:
an explicitly mapped `id` takes precedence; otherwise MI retains the source `id` or derives one from record content.
Configured `groups` populate `_groups`; `paired` mode also constructs `input` from the mapped member fields.
Mapping is neither text processing nor nested-field querying.

For example, this source record:

<!-- mapping-source -->
```json
{"id":"a1","prompt":"Hello","unused":123}
```

with the following mapping fragment:

<!-- mapping-config -->
```yaml
fields: {input: prompt}
```

normalizes to the following record. The unmapped `unused` field is discarded, while the original `id` remains:

<!-- mapping-result -->
```json
{"input":"Hello","id":"a1"}
```

See consuming operators for editing data, paired text, references, and other fields/constraints.

### Convert Existing Data

Convert CSV, Parquet, plain text, or raw benchmarks to JSON/JSONL first. For CSV, for example:

```python
import csv
import json
from pathlib import Path

with Path("source.csv").open(encoding="utf-8", newline="") as source:
    with Path("prompts.jsonl").open("w", encoding="utf-8") as target:
        for row in csv.DictReader(source):
            # Select and convert fields for the target operator.
            # CSV numeric and boolean columns initially contain strings.
            record = {"id": row["id"], "prompt": row["text"], "label": row["label"]}
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
```

This assumes a CSV with `id,text,label` columns, not a universal task conversion protocol.
Check nonempty records, unique IDs, types, labels/pairing, then use
`mi validate CONFIG.yaml --phase output` to check actual files and model encoding conditions.

## Advanced Usage (Usually Not Needed)

### Pretokenized Data and Exact Token Budgets

For exact second-moment token budgets, use the model's matching tokenizer revision
and write IDs directly into top-level `input_ids`. `attention_mask` may be omitted (all 1 by default);
only mask=1 positions enter statistics when supplied. Keep each record within context length,
preserve document boundaries, split long documents deterministically, and truncate the final record to the remaining budget.
Do not retokenize or rechunk subsequent budgets, which would alter existing token contexts.

Add this function to a preparation script; `documents` is a fixed-order text iterator,
and `tokenizer` a Hugging Face tokenizer loaded from the same model directory:

<!-- token-budget-function -->
```python
def budget_records(documents, tokenizer, budget, max_length=2048):
    if budget <= 0 or max_length <= 0:
        raise ValueError("budget and max_length must be positive")
    records, remaining = [], budget
    for document in documents:
        ids = tokenizer.encode(document, add_special_tokens=False)
        for start in range(0, len(ids), max_length):
            block = ids[start:start + min(max_length, remaining)]
            if not block:
                continue
            records.append({
                "id": f"block-{len(records)}",
                "text": tokenizer.decode(block),
                "input_ids": block,
                "attention_mask": [1] * len(block),
            })
            remaining -= len(block)
            if remaining == 0:
                assert sum(sum(r["attention_mask"]) for r in records) == budget
                return records
    raise ValueError("corpus contains fewer tokens than the requested budget")
```

This example adds no BOS/EOS; strict reproductions must follow their protocol and count special tokens in the budget.
For a source `wikipedia.jsonl` with a `text` field per line, call the function and save:

```python
import json
from pathlib import Path
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./models/gpt-j", local_files_only=True)
with Path("wikipedia.jsonl").open(encoding="utf-8") as source:
    documents = (json.loads(line)["text"] for line in source if line.strip())
    records = budget_records(documents, tokenizer, budget=32768)
with Path("statistics_32768.jsonl").open("w", encoding="utf-8") as target:
    for record in records:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
```

Set data `source` to the actual output and explicitly retain pretokenized fields:

```yaml
fields:
  id: id
  input: text
  input_ids: input_ids
  attention_mask: attention_mask
```

These mappings select source fields such as `input`/`input_ids`; the automatic `id`, `_groups`, and paired `input` rules above still apply.
Plain single-input layouts use IDs directly,
without retokenizing mapped `input`. `score_model` has a legacy top-level `text` compatibility branch:
retaining a field named `text` prioritizes its text encoding over ID layout. Use the explicit mapping above for pretokenized scoring,
without retaining extra top-level `text`. Retain `input` when required by the consumer, even with IDs.

For second-moment steps, set `sample_size: null`,
use every file record, and verify output `token_count` equals the budget.
Use the same data file for every layer; budget means tokens counted per layer.
`sample_size` limits records, not tokens.
Current statistics buffer activations; large budgets still need memory planning, which exact budgets do not eliminate.

### Paired Pretokenized Inputs

Each paired member may be text, an integer ID array, or an object containing `input_ids`; members may use different forms.
Text follows normal tokenization; ID arrays/objects create independent layouts without decode/encode,
automatic BOS/EOS, padding, truncation, or chunking. Exceeding tokenizer `max_length` fails.

For example, one member uses an array and the other an explicit padding mask:

```json
{"id":"pair-1","left":[1,8,9],"right":{"input_ids":[1,10,9,0],"attention_mask":[1,1,1,0]}}
```

Data fragment, placed in `environment.data`, not a complete experiment:

```yaml
pairs:
  source: ./data/pairs.jsonl
  loader: jsonl
  fields: {id: id, left: left, right: right}
  pairing: {mode: paired, fields: [left, right]}
```

Arrays default to all-1 masks; objects may supply `attention_mask` and `special_token_mask`,
matching that member's ID length with integer 0/1 entries. IDs must be nonempty nonnegative integer arrays, excluding booleans.
Each side needs ≥1 valid token; lengths/masks may differ. When using `input_member` or positive/negative aliases
to select a layout, `last` always denotes that side's last valid token.

Shared spans may be top-level; same-named member spans take precedence. Put side-specific spans in their own objects.
Spans use physical coordinates in each provided sequence and normal named-span rules; explicitly referenced spans must exist on each side.
Include every retained top-level member/span in `fields`; this mapping does not split member-internal fields.

Paired records must not also supply top-level `input_ids`, `attention_mask`, or `special_token_mask`,
to prevent one layout being applied to both sides. Mixed/invalid members fail runtime preflight instead of stringifying and continuing.
This requires a new execution package supporting paired pretokenization; older wheels still treat member arrays as text.

### Additional Assets

Prepare assets only when required or reusing external results. For example, MEMIT moments can reference
earlier statistics directly; declare assets for frozen contexts or externally loaded moments.
Minimal template content is `{"templates":["{input}"]}`:

```yaml
environment:
  assets:
    edit_contexts:
      kind: PromptTemplateSet
      source: ./assets/contexts.json
```

Use `contexts: [$env.assets.edit_contexts]` in MEMIT. Omitted contexts use only the original prompt;
omission does not provide paper-expanded contexts. External statistics use `kind: ActivationSecondMoment`,
with matching model identity, layer, component, dimensions; see [second moments](operators/observation/compute_activation_second_moment.md).
Prepare directions, scorers, protocols, etc. per consumer documentation; loadability and port-input compatibility are distinct requirements.

Output JSON wraps data with `artifact_type`, `payload`, etc. If an operator supports same-type external assets,
extract and save the required `payload`; do not pass the entire wrapper as a raw asset.
Retain referenced files for results with tensor sidecars.
See [Results and cache](execution.md#results-and-cache) for reading wrappers;
see producing operators for numeric fields. `ResidualDirection` vectors are directly in
`payload.values` (legacy `payload.direction`) as JSON arrays, without separate tensor files.

### Pinned Versions, Download Verification, and Offline Resources

Generic download tools live in `scripts/resources/`; run from the repository root with explicit destination paths. YAML paths remain relative to YAML files.
Downloads do not rewrite YAML; enter actual paths, pinned revisions, and checksums yourself.
Before running these examples, replace `COMMIT_SHA` with the pinned 40-character commit hash
and `SHA256_DIGEST` with the actual 64-character hexadecimal SHA-256 digest of the file.

```bash
python -m scripts.resources.download file https://example.org/data.jsonl my-study/data/data.jsonl --checksum SHA256_DIGEST
python -m scripts.resources.download file https://example.org/data.jsonl my-study/data/data.jsonl --checksum SHA256_DIGEST --offline-copy /path/to/verified.jsonl --offline
python -m scripts.resources.download model openai-community/gpt2 my-study/models/gpt2 --revision COMMIT_SHA
```

URL downloads publish only after SHA-256 verification; mismatching existing destinations fail. Model downloads select runtime files by default,
including shard indices; repeat `--allow` for explicit selections. `--offline` uses local resources only and rejects branch names as pinned versions.
See method READMEs for resource sources and input fields; complete experiments require the actual method-specific models/data.

Online model downloads first obtain pinned-commit metadata from Hugging Face, then verify each file's size and
Git blob/LFS hashes. Success writes `.mi-model-snapshot.json` into the destination, recording repository,
commit, file selection, and SHA-256 values. Network failures do not mark unverified old directories successful.
`model --offline` never accesses the Hub; it accepts only matching tool-generated manifests and reverifies all
selected files. Missing, changed, or extra files fail, except Hub `.cache` metadata. Offline verification must use
the same `--allow` selection as online download. Default scope verifies every default-selected file; explicitly selected models'
loadability is the caller's responsibility. Keep manifests/files together; manifests verify integrity, not signatures.
Existing manifest-free directories need one online verification. Use separate download directories if unrelated files are mixed in.

See the ModelScope source versions, model identities, and historical per-file SHA-256 values in
the [pinned snapshot manifest](modelscope_snapshots.md).

### Experiment-Specific Data Preparation

Method-specific programs live in `reproduce/<method>/prepare_data.py`,
maintained with experiment documentation/configurations. They are not distributed separately with the package. Run from repository root,
for example `python -m reproduce.h_neurons.prepare_data --help`.

Relative command arguments resolve against the working directory, required here to be the repository root;
YAML local paths resolve against the YAML directory.
See the [experiment index](../reproduce/README.md) for both forms pointing to the same file.

| Method | Data preparation and usage |
|---|---|
| CAST | [Convert pinned-source data](../reproduce/conditional_activation_steering/README.md#data-preparation) |
| H-Neurons | [Prepare the reduced-scale variant](../reproduce/h_neurons/README.md#data-preparation) |
| Impact of Co-occurrence | [Prepare pinned-source data](../reproduce/impact_of_cooccurrence/README.md#data-preparation) |
| Knowledge Circuits | [Convert question/answer sequences](../reproduce/knowledge_circuits/README.md#data-preparation) |
| sNeuron-TST | [Encode text by method rules](../reproduce/sneuron_tst/README.md#data-preparation) |
| Language-Specific Neurons | [Organize and encode language-specific text](../reproduce/language_specific_neurons/README.md#data-preparation) |

Preparation produces inputs without running experiments or rewriting YAML. Enter actual paths,
source versions, and generated-file checksums afterward; method-specific documentation governs data rules.
