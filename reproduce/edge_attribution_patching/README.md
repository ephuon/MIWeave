# edge_attribution_patching

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `eap_ioi_comparison.yaml`

Compare EAP rankings and ACDC path-dependent pruning on the same fixed IOI data, graph, and differentiable scorer.

```bash
mi validate reproduce/edge_attribution_patching/eap_ioi_comparison.yaml --phase static
mi inspect reproduce/edge_attribution_patching/eap_ioi_comparison.yaml --resolved
mi run reproduce/edge_attribution_patching/eap_ioi_comparison.yaml
```

### Inputs and Versions

- Model: `gpt2-small`; revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- `data.ioi_pairs`: `../data/eap_ioi_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "clean": "clean_prompt", "corrupted": "corrupted_prompt", "io_token": "io_token", "s_token": "s_token"}`; revision `not specified`, checksum `sha256:<replace-with-ioi-pairs-sha256>`.
- `assets.ioi_logit_difference_gradient_scorer`: `../assets/eap_ioi_logit_difference_scorer.json`; format `DifferentiableCircuitScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-eap-scorer-sha256>`.

### Resource Sources

- Method/preparation reference: [edge_attribution_patching_default](https://github.com/Aaquib111/edge-attribution-patching.git), commit `7124ef815b320383f2d29b0e2c2757075ed0c417`.
- OpenAI GPT-2 Small snapshot loaded through TransformerLens: `openai-community/gpt2`; pinned revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.

## `edge_attribution_patching.yaml`

Reproduce pure EAP top-k circuit discovery from the explicit minimal_implementation repository variant at commit 0cf6e462f39de232a021d3ee83984fdc1e5627ab.

```bash
mi validate reproduce/edge_attribution_patching/edge_attribution_patching.yaml --phase static
mi inspect reproduce/edge_attribution_patching/edge_attribution_patching.yaml --resolved
mi run reproduce/edge_attribution_patching/edge_attribution_patching.yaml
```

### Inputs and Versions

- Model: `gpt2-small`; revision: `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- `data.ioi_pairs`: `../data/eap_ioi_pairs.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "clean": "clean_prompt", "corrupted": "corrupted_prompt", "io_token": "io_token", "s_token": "s_token"}`; revision `not specified`, checksum `sha256:<replace-with-ioi-pairs-sha256>`.
- `assets.ioi_logit_difference_gradient_scorer`: `../assets/eap_ioi_logit_difference_scorer.json`; format `DifferentiableCircuitScorer`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-eap-scorer-sha256>`.

### Resource Sources

- Method/preparation reference: [edge_attribution_patching](https://github.com/Aaquib111/edge-attribution-patching.git), commit `0cf6e462f39de232a021d3ee83984fdc1e5627ab`.
- OpenAI GPT-2 Small snapshot loaded through TransformerLens: `openai-community/gpt2`; pinned revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

Clean/corrupted coordinates must align within pairs; io_token/s_token are scorer positive/negative targets. Comparisons share data, graph, scorer.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `ioi_pairs` (`eap_ioi_comparison.yaml`, `edge_attribution_patching.yaml`) | `id`: string or integer, unique within file<br>`clean_prompt`, `corrupted_prompt`: string<br>`io_token`, `s_token`: string or integer per scorer token encoding |

`ioi_pairs` source record format (`eap_ioi_comparison.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","clean_prompt":"When John and Mary went out, John gave a book to","corrupted_prompt":"When Mary and John went out, John gave a book to","io_token":" Mary","s_token":" John"}
```
