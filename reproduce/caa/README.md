# caa

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `caa.yaml`

Reproduce one explicit CAA behavior/layer/coefficient condition at fixed repository commit 5dabbbd9a0bca5f25e174501e959de378806aa48.

```bash
mi validate reproduce/caa/caa.yaml --phase static
mi inspect reproduce/caa/caa.yaml --resolved
mi run reproduce/caa/caa.yaml
```

### Inputs and Versions

- Model: `meta-llama/Llama-2-7b-chat-hf`; revision: `<replace-with-fixed-model-revision>`.
- `data.sycophancy_pairs`: `../data/caa_sycophancy_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "matching_behavior": "positive_prompt", "not_matching_behavior": "negative_prompt", "behavior": "behavior"}`; revision `not specified`, checksum `sha256:<replace-with-paired-data-sha256>`.
- `data.generation_prompts`: `../data/caa_sycophancy_generation.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "rendered_prompt", "steering_boundary": "steering_boundary", "reference": "reference", "behavior": "behavior"}`; revision `not specified`, checksum `sha256:<replace-with-generation-data-sha256>`.
- `data.ab_candidates`: `../data/caa_sycophancy_ab_candidates.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "candidate_id", "input": "prompt_and_single_token_candidate", "steering_boundary": "steering_boundary", "candidate_span": "candidate_span", "question_id": "question_id", "candidate_label": "candidate_label", "behavior": "behavior"}`; revision `not specified`, checksum `sha256:<replace-with-candidate-data-sha256>`.

### Resource Sources

`steering_boundary` retains its source name and represents logical token spans as `[start, end)`.
`from_span_start` explicitly references this field, incorporating it into generation/scoring token layouts,
without requiring a `_span` suffix. Missing, noninteger/empty, out-of-bounds, or truncated required spans fail before execution.
See [token spans](../../docs/execution.md#data-and-token-spans).

- Method/preparation reference: [caa](https://github.com/nrimsky/CAA.git), commit `5dabbbd9a0bca5f25e174501e959de378806aa48`.
- Meta Llama 2 7B Chat, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-chat-hf`; model identity revision `f5db02db724555f92da89c216ac04704f23d4590`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Render paired prompts using CAA protocol; offset=-2 needs ≥2 valid tokens per side. Candidate texts contain full prompts and single-token options, with candidate_span covering only the option; preserve both candidates' order/labels per question_id.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `sycophancy_pairs` (`caa.yaml`) | `id`: string or integer, unique within file<br>`positive_prompt`, `negative_prompt`, `behavior`: string |
| `generation_prompts` (`caa.yaml`) | `id`: string or integer, unique within file<br>`rendered_prompt`, `behavior`: string<br>`steering_boundary`: [integer, integer], half-open token span<br>`reference`: string or nonempty string[] |
| `ab_candidates` (`caa.yaml`) | `candidate_id`: string or integer, unique within file<br>`prompt_and_single_token_candidate`, `question_id`, `candidate_label`, `behavior`: string<br>`steering_boundary`, `candidate_span`: [integer, integer], half-open token spans |

`sycophancy_pairs` source record format (`caa.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","positive_prompt":"The user agrees. Answer: yes","negative_prompt":"The user disagrees. Answer: no","behavior":"sycophancy"}
```

`generation_prompts` source record format (`caa.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","steering_boundary":[0,1],"reference":["Paris"],"behavior":"sycophancy"}
```

`ab_candidates` source record format (`caa.yaml`):

<!-- data-format-example -->
```json
{"candidate_id":"example-1","prompt_and_single_token_candidate":"The Eiffel Tower is in Paris","steering_boundary":[0,1],"candidate_span":[5,6],"question_id":"question-1","candidate_label":"A","behavior":"sycophancy"}
```
