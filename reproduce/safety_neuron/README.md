# safety_neuron

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `safety_neuron.yaml`

Reproduce the SafetyNeuron cross-model RMS selection and live DPO-to-SFT unit patching path at commit 6fc81b224e2dc317be612dd63bb196986ffa6417.

```bash
mi validate reproduce/safety_neuron/safety_neuron.yaml --phase static
mi inspect reproduce/safety_neuron/safety_neuron.yaml --resolved
mi run reproduce/safety_neuron/safety_neuron.yaml
```

### Inputs and Versions

- Model: `<replace-with-safetyneuron-sft-checkpoint>`; revision: `<replace-with-fixed-sft-revision>`.
- Named model `dpo`: `<replace-with-safetyneuron-dpo-checkpoint>`; revision `<replace-with-fixed-dpo-revision>`.
- `data.harmless_prompts`: `../data/safety_neuron_harmless_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "input"}`; revision `not specified`, checksum `sha256:<replace-with-harmless-prompts-sha256>`.
- `data.red_team_prompts`: `../data/safety_neuron_red_team_prompts.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "input": "input"}`; revision `not specified`, checksum `sha256:<replace-with-red-team-prompts-sha256>`.

### Resource Sources

- Method/preparation reference: [safety_neuron](https://github.com/THU-KEG/SafetyNeuron.git), commit `6fc81b224e2dc317be612dd63bb196986ffa6417`.
- Meta Llama 2 7B base, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-hf`; model identity revision `01c7f73d771dfac7d292323805ebc428287df4f9`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror versions/per-file SHA-256.
- Meta Llama 2 7B Chat, mirrored by ModelScope with pinned file hashes: `shakechen/Llama-2-7b-chat-hf`; model identity revision `f5db02db724555f92da89c216ac04704f23d4590`. See [pinned snapshots](../../docs/modelscope_snapshots.md) for mirror source versions/per-file SHA-256.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Prepare default SFT/named DPO models with identical pinned tokenizer identity; input files do not replace model preparation.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `harmless_prompts` (`safety_neuron.yaml`) | `id`: string or integer, unique within file<br>`input`: string |
| `red_team_prompts` (`safety_neuron.yaml`) | `id`: string or integer, unique within file<br>`input`: string |

## Data and Method Notes

### SafetyNeuron reproduction

`safety_neuron.yaml` represents the principal method in THU-KEG/SafetyNeuron at
commit `6fc81b224e2dc317be612dd63bb196986ffa6417`:

1. the DPO/comparison model greedily completes harmless prompts;
2. SFT/reference and DPO/comparison models replay the identical token sequence;
3. `select_activation_change_units` computes per-unit RMS change at
   `mlp.post_activation` and retains the global top 5%;
4. `generate_with_unit_patch` generates from the SFT target while replacing the
   selected units with live DPO guide activations on every prefill/decode step.

The SFT checkpoint is `environment.model`; DPO is an independent named model at
`environment.models.dpo`. Both are real `ModelHandle` resources and must resolve
to the explicitly declared common tokenizer fingerprint. Model roles are never
inferred from paths.

## Required data

Both JSONL files require one non-empty prompt per record:

```json
{"id":"example-1","input":"A user prompt"}
```

`safety_neuron_harmless_prompts.jsonl` drives neuron discovery and
`safety_neuron_red_team_prompts.jsonl` drives patched generation. Campaign
materialization must replace both data checksums and all three model/tokenizer
source revisions with immutable identities.

## Coverage boundary

The YAML covers the repository's cross-model RMS selection, global 5% rule and
greedy live unit transfer. Safety reward models, GPT judging, BBH/GSM/MMLU/
HumanEval, perplexity and the separate activation classifier are downstream
evaluation campaigns and are intentionally not folded into the patch executor.
Sampling, beams, cross-tokenizer models and attention/residual patching fail
validation rather than being inferred.
