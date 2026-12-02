# acdc

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `acdc_ioi.yaml`

Discover an IOI circuit with corrupted-activation ACDC.

```bash
mi validate reproduce/acdc/acdc_ioi.yaml --phase static
mi inspect reproduce/acdc/acdc_ioi.yaml --resolved
mi run reproduce/acdc/acdc_ioi.yaml
```

### Inputs and Versions

- Model: `gpt2-small`; revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- `data.ioi_pairs`: `../data/ioi_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "clean": "clean_prompt", "corrupted": "corrupted_prompt"}`; revision `not specified`, checksum `sha256:<replace-with-ioi-pairs-sha256>`.

### Resource Sources

- Method/preparation reference: [acdc](https://github.com/ArthurConmy/Automatic-Circuit-Discovery.git), commit `bc99ace817974b5584b7ee203d596a8e2bbcd399`.
- OpenAI GPT-2 Small snapshot loaded through TransformerLens: `openai-community/gpt2`; pinned revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Generate clean/corrupted prompts from the same template, preserving graph-required position/length compatibility.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `ioi_pairs` (`acdc_ioi.yaml`) | `id`: string or integer, unique within file<br>`clean_prompt`, `corrupted_prompt`: string |

## Data and Method Notes

### ACDC Reproduction Configuration

`acdc_ioi.yaml` expresses a single ACDC search for paper IOI Figure 1: GPT-2 Small, per-record clean/ABC-corrupted inputs, last-token KL objective, corrupted-activation patching, threshold `0.0575`, default descending-head traversal, and input–output-path cleanup used before plotting.

The repository implements ACDC execution; this recipe does not bundle formal model/data. Prepare them, then run a single search with these settings.

## 1. Workflow

```text
ioi_pairs
├── clean member ───────┐
└── corrupted member ──┴── acdc.discover_circuit
                              ├── CircuitGraph
                              └── EdgeDecisionTable
```

Candidate graph construction, activation caches, per-edge patches, scoring, and pruning occur within one step. Outputs retain a standardized circuit and auditable edge decisions.

## 2. Input Files

### `data/ioi_pairs.jsonl`

Each line must contain corresponding clean/corrupted prompts:

```json
{"id":"ioi-0001","clean_prompt":"When Alice and Bob went to the store, Bob gave a book to","corrupted_prompt":"When Alice and Bob went to the store, Charlie gave a book to"}
```

Requirements:

- `id` is unique within the dataset;
- clean/corrupted prompts have equal lengths under the same tokenizer;
- both target positions are the last valid token;
- order and text are fixed before YAML execution, not generated randomly online by the operator.

Paper Figure 1 uses 50 single-template IOI clean examples with ABC corruptions. Other templates, counts, or corruption distributions may run but are not exact reproductions of that figure.

## 4. Interpret Results

`CircuitGraph` contains full candidate node/edge dictionaries and edges retained after threshold search and `input_output_paths`. `EdgeDecisionTable` shares graph granularity/node dictionaries and records actual test order:

- current-subgraph KL before testing;
- KL after temporary candidate removal;
- their difference;
- `prune` or `keep`;
- remaining search edges after the decision;
- automatic incoming-edge removal for disconnected fixed-repository nodes, without fabricated decision rows;
- search-end edge count, path-cleanup removals, and final count.

Both outputs share model/data/objective/graph/discovery fingerprints. ACDC is sensitive to data, metric, graph granularity, traversal, and threshold; compare fingerprints, YAML, and operator versions, not only final edge counts.

## 5. Coverage Boundaries

This YAML does not execute:

- multi-threshold sweeps or ROC/AUC;
- TPR/FPR comparison with manual IOI circuits;
- zero ablation;
- combined attention-input graphs;
- neuron/residual-dimension or token-position graphs;
- per-round images, Plotly, pickle, or W&B outputs;
- SP, HISP, or other circuit-discovery baselines.

These are unnecessary for a single core ACDC search; compose multiple Core IR experiments and later general evaluation/rendering steps when needed.
