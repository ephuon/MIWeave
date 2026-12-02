# grokking_progress_measures

[English](README.md) | [中文](README_ZH.md)

Read [resource and validation conventions](../README.md#resource-and-validation-conventions) before running.

## `grokking_progress_measures.yaml`

Modular-addition progress measures at repository commit 23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1.

```bash
mi validate reproduce/grokking_progress_measures/grokking_progress_measures.yaml --phase static
mi inspect reproduce/grokking_progress_measures/grokking_progress_measures.yaml --resolved
mi run reproduce/grokking_progress_measures/grokking_progress_measures.yaml
```

### Inputs and Versions

- Model: `../models/modular_addition_architecture.json`; revision: `sha256:<replace-with-architecture-sha256>`.
- `data.modular_addition`: `../data/mod113_addition_grid.jsonl`; format `jsonl`.
  Field mapping (operator field → source column): `{"id": "id", "a": "a", "b": "b", "c": "c", "input": "token_sequence", "split": "split"}`; revision `not specified`, checksum `sha256:<replace-with-grid-sha256>`.
- `assets.mainline_checkpoints`: `../assets/mod113_checkpoint_manifest.json`; format `CheckpointSeriesManifest`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-manifest-sha256>`.
- `assets.mod113_fourier_basis`: `../assets/mod113_fourier_basis.npz`; format `tensor`.
  Asset content follows the consuming interface; revision `not specified`, checksum `sha256:<replace-with-basis-sha256>`.

### Resource Sources

- Method/preparation reference: [grokking_progress_measures](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper.git), commit `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`.
- Pinned upstream TransformerLens modular-addition architecture: `grokking_progress_measures`; revision `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`; source file `paper mainline architecture manifest`.

## Data Fields and Format Examples

Types use source column names matching mapping right sides. Examples illustrate formats, not paper data or runnable datasets; recalculate token spans/vocabulary IDs for the actual model.

a,b in [0,113), c=(a+b)%113, split=train/test; also needs architecture-matched checkpoints and orthogonal Fourier basis. token_sequence is input text; operator constructs actual network input from a,b.

No dedicated preparation script is included. Manually convert existing data using the types below, then replace paths/revisions/checksums. See "Resource Sources" for upstream versions; pass cumulative `output` preflight after preparation.

| Data source (configuration entry) | Source columns and types |
|---|---|
| `modular_addition` (`grokking_progress_measures.yaml`) | `id`: string or integer, unique within file<br>`a`, `b`, `c`: nonnegative integer<br>`token_sequence`, `split`: string |

`modular_addition` source record format (`grokking_progress_measures.yaml`):

<!-- data-format-example -->
```json
{"id":"example-1","a":1,"b":2,"c":3,"token_sequence":"1 2 =","split":"train"}
```
