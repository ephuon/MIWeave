# Execution, Results, and Troubleshooting Reference

[English](execution.md) | [中文](execution_ZH.md)

Use this page to look up specific questions; it is not required reading before configuration. See [Configure experiments](usage.md) for the workflow.

## Paths and Resources

All local relative paths resolve against **the YAML directory**, including data, assets, local model paths,
`cache_dir`, and `output_dir`, independently of the command's working directory. For example:

```text
my-study/
├── experiment.yaml
└── data/
    └── prompts.jsonl
```

Specify `source: ./data/prompts.jsonl` in `experiment.yaml`. When moving YAML files,
adjust relative paths to retain their original targets. Preflight checks do not download or create missing files.

The built-in model backends are `toy`, `transformers`, and `transformer_lens`.
`toy` supports `source: toy`; Transformers loads local models or Hugging Face models with pinned revisions,
and also provides offline small models such as `builtin://tiny-gpt2`, `builtin://tiny-bert`,
and `builtin://tiny-llama`. TransformerLens provides
`builtin://tiny-tlens-gpt2`, explicit configuration JSON, and supported local GPT-2 loading.
Small models verify workflows; they are not trained real-world models.

Specify a pinned `revision` for remote models. For local data and assets, supply
`checksum: sha256:<64 hexadecimal digits>`. Replace revision/checksum placeholders in examples.
See [resource tools](resources.md) for downloading and conversion.

The default is `allow_network: false`; model loading uses only local files or existing caches.
Set `environment.runtime.allow_network: true` explicitly when network access is needed.
Custom model-repository code is controlled separately by `environment.model.trust_remote_code: true`,
independently of network access.

`environment.models.<name>` declares additional base models, referenced by steps through
`$env.models.<name>`. Additional models must share the default model's tokenizer fingerprint;
ordinary asset files cannot serve as model inputs. A backend's support for a model does not imply
every operator supports it: for example, BERT supports activation capture and probing but not operations requiring causal generation.

## Data and Token Spans

`fields` maps source columns to operator field names. For example:

```yaml
fields:
  id: sample_id
  input: prompt_text
  label: category
```

Prefer the aliases declared here in operator parameters. `pairing: paired` means one record contains
two inputs; `pairing: labeled` distinguishes classes by label without automatically matching records.
For sample-by-sample correspondence, specify matching parameters explicitly as documented by the operator.

Token spans are half-open `[start, end)`: `[2, 5]` denotes tokens 2, 3, and 4.
Bounds must be non-boolean integers satisfying `0 <= start < end` and input-length limits.
Spans for text inputs use logical coordinates; the tokenizer handles offsets caused by special tokens and padding.
Inputs already supplying `input_ids` use physical coordinates in that sequence.

When an operator requires named spans, supply those fields in the data and explicitly select them in parameters.
The system recognizes legacy `_span` fields and span fields declared by consuming steps; it does not infer spans from arbitrary pairs of numbers
or infer answer spans automatically. `last` denotes the last token
whose attention mask is 1; prompt and generation spans are handled separately. If no window fully retains
a required span after truncation or chunking, validation fails.

## Model Layers and Components

Layers are **zero-based**: the first Transformer block is layer 0; embeddings are represented separately.
If the reference repository uses `hidden_states[d]` for depth d, `d >= 1` corresponds to block
`d - 1`; do not copy paper numbering directly without conversion. DoLa's embedding depth
uses the literal `embedding`; see the relevant operator for details.

| Component | Meaning |
|---|---|
| `embedding.output` | Embedding output, separate from block 0 |
| `layer.input` | Residual entering the block |
| `attention.output` | After attention output projection, before residual addition |
| `mlp.nonlinearity_output` | After MLP nonlinearity, before gating multiplication |
| `mlp.post_activation` | Tensor entering the MLP output/down projection |
| `mlp.output` | After MLP output/down projection, before residual addition |
| `layer.output` | Residual after the complete block |

TransformerLens graph operators also support coordinates such as `token_embedding.output`,
`position_embedding.output`, `attention.input`, `attention.head_result`,
`mlp.input`, and `model.output`. For `attention.input`, `q`, `k`, `v`,
and `combined` are distinguished by explicit ports; `combined` is not Q input.
Support for components and head/feature/position coordinates depends on model adapters and operators;
unsupported combinations fail preflight validation. Internal module paths are not universal component names.

## Results and Cache

Top-level `outputs` selects step results to save; its purpose differs from
`environment.runtime.output_dir`, which selects the save directory. For example:

```yaml
environment:
  runtime:
    cache_dir: ./.mi_cache
    output_dir: ./runs/my-study

outputs:
  - $steps.information.metrics
```

This is a configuration fragment; include it in a complete YAML with models, data, and steps.
Each successful run creates a separate `run_id` subdirectory under `output_dir`:

```text
runs/my-study/<run_id>/
├── manifest.json
└── outputs/
    ├── 000.json
    └── ...
```

If `output_dir` is omitted, results are stored under the YAML directory in
`runs/<experiment.name>/<run_id>/`. The command's `manifest` output gives the exact manifest location.
The manifest records resolved configuration and paths, resource identities, the actual execution environment, step status, final outputs,
and provenance. Outputs are numbered JSON files in top-level reference order; the manifest maps references to results.

`manifest["outputs"]` maps complete output references to result objects, not filename strings.
Result objects contain `artifact_type`, `payload`, `storage_location`, and provenance fingerprints;
`storage_location` points to the numbered JSON file for the same object. Read the probing example's final result as follows:

<!-- guide-read-result -->
```python
import json
from pathlib import Path

manifest_path = Path("runs/my-study/<run_id>/manifest.json")  # Use the path returned by the run.
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
artifact = manifest["outputs"]["$steps.information.metrics"]
payload = artifact["payload"]
```

You can also read `outputs/000.json` directly; its top level is still a result object, so extract `payload`.
The producing operator defines `payload` fields; do not infer them solely from type names.
For example, values in `ResidualDirection` are under `payload.values`, whereas `TokenScoreTable` uses
the `nll` array in each record of `payload.rows`; see the operator for coordinates and ranges.

Caches support repeating identical steps; the default directory is `.mi_cache/` under the YAML directory.
Reuse depends on configuration, resource identity, implementation version, and result completeness. Corrupt files, version mismatches,
and runtime objects unsupported for persistence do not produce valid cache hits. Multi-device caches are also isolated by world size.
`cache_hits` counts steps loaded from cache in this run; it does not mean every step was recomputed.

After a run, to avoid reusing old step caches, specify a new
`cache_dir` in YAML. When retaining results, keep referenced tensor files and derived-model bundles as well;
these may reside in the cache directory. Copying only `manifest.json` does not guarantee results can be reloaded.
Delete a result and its dependencies together only after confirming they are no longer needed.

## Shared Results and Numerical Settings

Directions, activations, probes, and weight updates record model, tokenizer, data, and coordinate provenance.
Keep provenance compatible when using these results across steps. For operations comparing models, explicitly declare
model roles as documented; do not edit provenance fields to bypass validation.
Model editing and training produce derived models. Temporary hooks and model state are cleaned up on completion
or exceptions. Each operator documents the scope of permanent changes, training, and cleanup.

Actual probe evaluation records and complete training provenance are distinct information.
`select_probe_ranked_candidates` checks candidate records against the prediction domain's content, IDs, and order;
a smaller evaluation set is not the same domain as the complete training set.

The `source_dtype` of attention-probability outputs records the actual capture precision.
Offline attention scoring uses it to validate low-precision rounding errors without renormalizing probabilities.
Do not modify this field to pass invalid data through validation. Legacy data without precision metadata still uses
strict validation. See [attention capture](operators/observation/capture_attention_maps.md)
and [attention outlier scoring](operators/evaluation/score_attention_outliers.md) for detailed rules.

Transformers `dtype: auto` preserves loaded parameter precision.
`attention_implementation` explicitly chooses the attention implementation;
`layer_norm_implementation: legacy_tf` is a BERT-only compatibility setting for the legacy formula,
defaulting to `native`. Other backends reject these Transformers-specific settings.
Choose paper/reference numerical variants explicitly according to operator documentation; model names do not enable them automatically.

## Errors and Common Remedies

Errors are JSON containing code and phase, with step, field, and record details where applicable.
Resolve the earliest reported phase first, then validate again.

| Situation | Remedy |
|---|---|
| `MI-PARAM-001` | Remove the unknown parameter or use the documented parameter name |
| `MI-PARAM-002` | Supply missing required parameters |
| `MI-PARAM-003` | Check types, ranges, enums, and parameter combinations; numeric strings are not converted automatically |
| Missing resource or checksum mismatch | Resolve paths relative to the YAML directory and verify file contents and hashes |
| Unsupported backend, component, or layer | Use a supported model and coordinates that actually exist in that model |
| `MI-RUNTIME-002` | Check the explicitly selected device and its drivers/framework; no automatic CPU fallback occurs |
| Out-of-bounds or truncated span | Check token coordinates and length settings; prepare data retaining the full required span |

The current configuration/operator parameter models define fields, defaults, and aliases. For version compatibility, see
[Compatibility](compatibility.md).

## Execution and Validation

Validation accumulates through parse → static → resolve → capability → dataset → runtime → output.
These check syntax, operators/references, resources, backend capabilities, data, actual model encoding, and output conditions, respectively.
`mi inspect CONFIG.yaml --resolved` displays resolved configurations and paths without checking file existence.
Use `mi validate CONFIG.yaml --phase resolve` to check resource existence, or `--phase output` for more complete preflight checks.
Successful preflight checks do not guarantee scientific conclusions or sufficient memory/disk for full experiments.
