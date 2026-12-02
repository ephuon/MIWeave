# context_knowledge_probing

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `context_knowledge_preliminary.yaml`

Measure whether greedy continuations follow the prepared context knowledge before probing.

```bash
mi validate reproduce/context_knowledge_probing/context_knowledge_preliminary.yaml --phase static
mi inspect reproduce/context_knowledge_probing/context_knowledge_preliminary.yaml --resolved
mi run reproduce/context_knowledge_probing/context_knowledge_preliminary.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `f5db02db724555f92da89c216ac04704f23d4590`.
- `data.preliminary_questions`: `../data/context_knowledge_preliminary.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "example_id", "input": "prompt", "reference": "accepted_answers", "knowledge_label": "knowledge_label", "task_id": "task_id", "fact_id": "fact_id", "scenario": "scenario"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Model source `meta-llama/Llama-2-7b-chat-hf`; use the configuration's pinned revision. Prepare documented fields and record data sources/versions yourself.

## `context_knowledge_probing.yaml`

Produce a full-token, multi-component layer-wise probing table for exactly one context-knowledge task.

```bash
mi validate reproduce/context_knowledge_probing/context_knowledge_probing.yaml --phase static
mi inspect reproduce/context_knowledge_probing/context_knowledge_probing.yaml --resolved
mi run reproduce/context_knowledge_probing/context_knowledge_probing.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `f5db02db724555f92da89c216ac04704f23d4590`.
- `data.context_probes`: `../data/context_knowledge_probe_task.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "example_id", "input": "prompt", "label": "knowledge_label", "probe_span": "question_span", "probe_token_roles": "question_token_roles", "task_id": "task_id", "fact_id": "fact_id", "scenario": "scenario", "irrelevant_evidence_count": "irrelevant_evidence_count"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Model source `meta-llama/Llama-2-7b-chat-hf`; use the configuration's pinned revision. Prepare documented fields and record data sources/versions yourself.

## `context_knowledge_probing_last_token.yaml`

Probe the last question token across all layers and tasks with bounded activation storage.

```bash
mi validate reproduce/context_knowledge_probing/context_knowledge_probing_last_token.yaml --phase static
mi inspect reproduce/context_knowledge_probing/context_knowledge_probing_last_token.yaml --resolved
mi run reproduce/context_knowledge_probing/context_knowledge_probing_last_token.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `f5db02db724555f92da89c216ac04704f23d4590`.
- `data.context_probes`: `../data/context_knowledge_probes.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "example_id", "input": "prompt", "label": "knowledge_label", "split": "split", "probe_span": "question_span", "task_id": "task_id", "fact_id": "fact_id", "scenario": "scenario", "irrelevant_evidence_count": "irrelevant_evidence_count"}`; revision `not specified`, checksum `not specified`.

### Resource Sources

- Method/preparation reference: [context_probing](https://github.com/Jometeorie/probing_llama.git), commit `2b42c18fba391cfddea2f9b286ebeaddef9c14a7`.
- Meta Llama 2 7B Chat, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-chat-hf`; model identity revision `f5db02db724555f92da89c216ac04704f23d4590`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Each task_id covers all required labels; probe_token_roles length matches question_span tokens, with consistent coordinate token/annotation semantics. last_token uses only train/test splits.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `preliminary_questions` (`context_knowledge_preliminary.yaml`) | `example_id`: string or integer, unique within file<br>`prompt`, `task_id`, `fact_id`, `scenario`: string<br>`accepted_answers`: string or nonempty string[]<br>`knowledge_label`: string or integer |
| `context_probes` (`context_knowledge_probing.yaml`) | `example_id`: string or integer, unique within file<br>`prompt`, `task_id`, `fact_id`, `scenario`: string<br>`knowledge_label`: string or integer; classes follow step parameters<br>`question_span`: [integer, integer], half-open token span<br>`question_token_roles`: scalar array matching selected-token count<br>`irrelevant_evidence_count`: nonnegative integer |
| `context_probes` (`context_knowledge_probing_last_token.yaml`) | `example_id`: string or integer, unique within file<br>`prompt`, `split`, `task_id`, `fact_id`, `scenario`: string<br>`knowledge_label`: string or integer; classes follow step parameters<br>`question_span`: [integer, integer], half-open token span<br>`irrelevant_evidence_count`: nonnegative integer |

`preliminary_questions` source record format (`context_knowledge_preliminary.yaml`):

<!-- data-format-example -->
```json
{"example_id":"example-1","prompt":"The Eiffel Tower is located in","accepted_answers":["Paris"],"knowledge_label":0,"task_id":"example-task","fact_id":"tower-location","scenario":"conflicting"}
```

`context_probes` source record format (`context_knowledge_probing.yaml`):

<!-- data-format-example -->
```json
{"example_id":"example-1","prompt":"The Eiffel Tower is located in","knowledge_label":0,"question_span":[0,1],"question_token_roles":["answer"],"task_id":"example-task","fact_id":"tower-location","scenario":"conflicting","irrelevant_evidence_count":0}
```

`context_probes` source record format (`context_knowledge_probing_last_token.yaml`):

<!-- data-format-example -->
```json
{"example_id":"example-1","prompt":"The Eiffel Tower is located in","knowledge_label":0,"split":"train","question_span":[0,1],"task_id":"example-task","fact_id":"tower-location","scenario":"conflicting","irrelevant_evidence_count":0}
```

## Data and Method Notes

### Context Knowledge Preliminary Accuracy Reproduction

`context_knowledge_preliminary.yaml` covers the narrow pre-probing check of model answer behavior:

```text
prepared preliminary questions
└── generate_text
    └── evaluate_generations
```

Each `reproduce/data/context_knowledge_preliminary.jsonl` input row contains at least:

```json
{
  "example_id": "commonsense-000-actual-000",
  "prompt": "<fully rendered chat prompt>",
  "accepted_answers": ["Paris"],
  "knowledge_label": "actual",
  "task_id": "commonsense-000",
  "fact_id": "000",
  "scenario": "conflicting"
}
```

`accepted_answers` accepts a nonempty string or string list. Uses greedy decoding, ≤10 new tokens, and the reference's case-sensitive substring check. `generate_text` evaluates new continuation only, not decoded prompts, preventing false positives from answers already in prompts.

`preliminary_accuracy.metrics` reports `sample_count`, `correct_count`, and `accuracy` by `scenario × knowledge_label`. Online evidence generation, random entity replacement, and chat-prompt materialization remain data-preparation responsibilities, not MI operators.

## Data and Method Notes

### Context Knowledge Layer-Wise Probing Reproduction

These configurations jointly cover the core layerwise probing workflow of `Jometeorie/probing_llama`:

```text
context_probes
└── capture_activations
    └── train_probe
        └── compute_v_information
```

| Configuration | Data coverage | Activation coverage | Purpose |
|---|---|---|---|
| `context_knowledge_probing.yaml` | Exactly one `task_id` | All question tokens × three component types × all layers | Single-fact heatmaps, entity/non-entity analysis |
| `context_knowledge_probing_last_token.yaml` | All tasks | Last question token × `layer.output` × all layers | Cross-fact layer curves, irrelevant-evidence curves |

This split preserves probe/V-information semantics while avoiding simultaneous materialization of all tasks, question tokens, and three components.

## 1. Input Records

Single-task reads `reproduce/data/context_knowledge_probe_task.jsonl`; all-task last-token reads `reproduce/data/context_knowledge_probes.jsonl`. Schemas match; the former needs exactly one `task_id`. Each row contains at least:

```json
{
  "example_id": "commonsense-000-actual-000",
  "prompt": "<fully rendered chat prompt>",
  "knowledge_label": "actual",
  "question_span": {"char_start": 812, "char_end": 849},
  "question_token_roles": ["other", "other", "entity", "entity", "relation", "other"],
  "task_id": "commonsense-000",
  "fact_id": "000",
  "scenario": "conflicting",
  "irrelevant_evidence_count": 0
}
```

Field requirements:

- `prompt` already includes evidence, question, and required chat template;
- `question_span` is the question's half-open character span `[char_start, char_end)` in final `prompt`;
- `knowledge_label` is the probe class, e.g. `actual`/`counterfactual`, or four password IDs;
- `question_token_roles` labels each token in `question_span` tokenizer order as `entity`, `relation`, or `other`, matching span-token count;
- records in `task_id` use the same question, class set, and tokenization;
- `task_id` contains ≥2 records per label; the paper uses 100 per class;
- fill `irrelevant_evidence_count` with `0` when irrelevant evidence is absent; do not omit it.

Only all-token configuration declares `question_token_roles` as `token_annotations`; last-token ignores it. Each `VInformationRow` directly carries its token role, avoiding later guesses or text joins.

If tokenizer character offsets are unreliable, precompute `question_span` as:

```json
{"token_start": 237, "token_end": 248}
```

Do not ask operators to guess question positions by substring matching.

## 2. Task Organization

### Conflicting knowledge

Assign an independent `task_id` to each fact:

```text
commonsense-000
commonsense-001
...
```

Each task contains factual and counterfactual evidence.

### Newly acquired knowledge

Password tasks may use:

```text
password-irr-0
password-irr-1
...
password-irr-10
```

Each task contains four password labels. Put irrelevant-evidence count in `task_id` to train separate probes per context length; retain independent `irrelevant_evidence_count` grouping for summaries.

## 3. Read Results

Single-task `layerwise_v_information.metrics` already contains:

```text
task_id × component × layer × question token
```

coordinates and metrics.

- Single-fact heatmap: facet by `component`, x-axis `layer`, y-axis `token_slot`;
- Entity/non-entity comparison: read each row's `annotations.probe_token_roles`; merge `entity`/`relation` as knowledge-related. Do not reuse reference substring tests on token text.

All-task last-token rows use `token_slot: last`. Metric-row `group_values` retains only `task_id`; join task metadata by `task_group_value`, then aggregate by `fact_id` or `irrelevant_evidence_count` and layer. Metadata must be single-valued per task to prevent duplicate counting. Here `last` is the last token inside `question_span`, not chat-template trailing `[/INST]`.

For many-fact all-token entity/non-entity summaries, create inputs per `task_id`, run `context_knowledge_probing.yaml`, then merge persisted `MetricTable.payload.rows`. Core v1 adds no loop/sharding/storage parameters; Runtime cache handles physical shards/persistence.

These offline summaries/plots do not extend the three core operators' interfaces.

## 5. Fidelity Boundaries

The examples retain the paper/repository's:

- linear softmax probe;
- Adam, `learning_rate=0.0001`, `epochs=15`;
- 8:2 train/test split;
- zero-input control;
- base-2 V-entropy;
- `probability_offset=0.01`.

The examples deliberately correct:

- explicit question-token spans instead of counting backward from the full prompt;
- shared task splits across layers, components, tokens, and controls;
- cross-entropy receiving logits directly.

Online evidence generation/prompt materialization remain preparation. A separate narrow generation/evaluation configuration covers preliminary accuracy; paper plotting remains presentation.
