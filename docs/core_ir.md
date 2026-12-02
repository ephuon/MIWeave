# YAML Configuration Reference

[English](core_ir.md) | [中文](core_ir_ZH.md)

After choosing steps with [Configure experiments](usage.md), use this page to fill in the configuration.
The tokenizer inherits from the model by default; omit `assets` when no additional asset is required.
Unknown fields and operator parameters are rejected.

## Minimal Runnable Configuration

This follows the [quickstart](../examples/quickstart/README.md), demonstrating three steps with the toy model.
Also copy the [data file](../examples/quickstart/data/prompts.jsonl), preserving relative paths.
`tokenizer: {source: inherit}` can be omitted; this example retains it to match the repository example.

```yaml
schema_version: mi.core/v1
experiment:
  name: quickstart
  description: Capture activations, fit a small probe, and report information scores
environment:
  model:
    backend: toy
    source: toy
    revision: builtin-v1
  tokenizer:
    source: inherit
  data:
    prompts:
      source: ./data/prompts.jsonl
      loader: jsonl
      fields: {id: id, input: prompt, label: label}
      groups: {task_id: task}
  runtime:
    seed: 7
    device: cpu
    dtype: float32
    cache_dir: ./.mi_cache
    output_dir: ./runs
steps:
  - id: capture
    operator: capture_activations
    inputs: {data: $env.data.prompts}
    params:
      components: [layer.output]
      layers: [0]
      tokens: {position: last}
  - id: probe
    operator: train_probe
    inputs: {activations: $steps.capture.activations}
    params:
      probe: linear
      group_by: task_id
      label_field: label
      controls: [zero_input]
      learning_rate: 0.05
      epochs: 100
  - id: information
    operator: compute_v_information
    inputs: {predictions: $steps.probe.predictions}
    params: {probability_offset: 0.01}
outputs:
  - $steps.information.metrics
```

This is a complete configuration. All other YAML blocks are fragments for the corresponding locations.
See the [user guide](usage.md#4-validate-run-and-view-results) for installation and execution commands.

## Top-Level Fields

| Field | Required | Type, allowed values, and defaults |
|---|---|---|
| `schema_version` | Yes | Fixed at `mi.core/v1` |
| `experiment` | Yes | Object; `name` is required, 1–128 characters; `description` defaults to an empty string, up to 4096 characters; `tags` defaults to `[]`, up to 32 unique tags of 1–64 characters |
| `environment` | Yes | Shared environment; `model` and a nonempty `data` are required |
| `steps` | Yes | Nonempty list of steps executed in order; each `id` must be unique |
| `outputs` | Yes | Nonempty list of unique step-output references |

## Models

A typical local Transformers model:

```yaml
model:
  backend: transformers
  source: ./models/gpt-j
```

| `environment.model` field | Required | Type, allowed values, and defaults |
|---|---|---|
| `backend` | Yes | `toy`, `transformers`, `transformer_lens` |
| `source` | Yes | Nonempty string: local directory, model ID, or supported `builtin://` source; use `toy` for toy |
| `revision` | Conditionally required | Defaults to `null`; remote models require a pinned version, local directories may omit it |

Local directories need model configuration, weights, and tokenizer files; see [Prepare models](resources.md#prepare-models).
Remote models load only from local caches by default; see advanced usage for downloads and network access.
A backend's ability to load a model does not imply operator support. Follow each operator's applicability requirements.

## Data

`environment.data` must declare at least one named data source. Required record fields depend on the consuming operator.

| `environment.data.<name>` field | Required | Type, allowed values, and defaults |
|---|---|---|
| `source` | Yes | Nonempty local file path, relative to the YAML directory |
| `loader` | Yes | `json` or `jsonl` |
| `fields` | No | Defaults to `null`, retaining source fields; otherwise maps operator-consumed record field names → source column names. Unmapped source fields are discarded, except automatically retained/generated fields described below |
| `groups` | No | Defaults to `{}`; group name → original field name; step parameters such as `group_by` refer to these group names |

When `fields` is specified, unmapped source fields are discarded, but MI still ensures `id` exists:
an explicitly mapped `id` takes precedence; otherwise the source `id` is retained or an ID is derived from record content.
Configured `groups` populate `_groups`; `paired` mode also constructs `input` from the mapped member fields.

```yaml
data:
  prompts:
    source: ./data/prompts.jsonl
    loader: jsonl
    fields: {id: id, input: prompt, label: label}
    groups: {task_id: task}
```

Each JSON/JSONL record is an object. Provide a unique string or integer `id` where possible; otherwise it is derived from content.
See [Prepare data](resources.md#prepare-data) for formats and conversion examples.
Field mapping does not interpret `a.b` as a nested object path; grouping does not automatically pair records.

## Common Runtime Settings

`environment.runtime` may be omitted entirely. Algorithm parameters belong in step `params`.

| Field | Default | Type and allowed values |
|---|---|---|
| `seed` | `0` | Integer, 0–4294967295 |
| `device` | `auto` | `cpu`, `cuda`/`cuda:N`, `xpu`/`xpu:N`, `npu`/`npu:N`, `mps`; auto selects an available device |
| `dtype` | `auto` | `auto`, `float32`, `float16`, `bfloat16` |
| `output_dir` | `null` | Output directory; defaults to `runs/<experiment.name>/<run_id>/` under the YAML directory |
| `cache_dir` | `./.mi_cache` | Step cache directory, relative to the YAML file |

See [devices](devices.md) for device dependencies. For output and cache retention, see
[Results and cache](execution.md#results-and-cache).

## Steps and References

| `steps[]` field | Required | How to specify |
|---|---|---|
| `id` | Yes | Unique string matching `^[A-Za-z_][A-Za-z0-9_.-]*$`; simple letters, digits, and underscores are recommended |
| `operator` | Yes | A registered name from the [capability overview](operators/README.md); dots are part of the name |
| `inputs` | No | Defaults to `{}`; port name → reference or list of references, depending on whether the operator accepts multiple inputs |
| `params` | No | Defaults to `{}`; constant parameters as specified by the operator |

| Referenceable object | Syntax |
|---|---|
| Default model | `$env.model` |
| Declared data | `$env.data.<name>` |
| Output from an executed step | `$steps.<step_id>.<output_port>` |
| Additional model (optional) | `$env.models.<name>` |
| Tokenizer (optional) | `$env.tokenizer` |
| External asset (optional) | `$env.assets.<name>` |

Referenced names and ports must exist and types must match; references do not convert types.
Only earlier steps may be referenced; loops and conditional branches are unsupported. Models, tokenizers, and runtime settings
are supplied automatically to steps that need them. Specify a model port explicitly only for another model or a derived model.

```yaml
- id: edited_scores
  operator: score_continuations
  inputs:
    data: $env.data.edit_evaluation
    model: $steps.apply_edit.model
```

This fragment depends on a declared `edit_evaluation` and an earlier `apply_edit.model`.
Pass the new model explicitly to subsequent scoring steps; omitting `model` still uses the default environment model.

## Final Outputs

```yaml
outputs:
  - $steps.information.metrics
```

`outputs` selects defined step outputs for persistence; it does not declare ports and cannot directly reference environment resources.
Intermediate results not selected as final outputs remain available to subsequent steps. For result JSON and provenance manifests, see
[Run and view results](usage.md#4-validate-run-and-view-results).

## Advanced Usage (Usually Not Needed)

### Tokenizer

Usually omit `environment.tokenizer`; its source and version inherit from the model by default.

| Field | Default | Type and allowed values |
|---|---|---|
| `source` | `inherit` | Inherit from the model, or use a local path/model ID; `null` applies only to backends supporting that state |
| `revision` | `inherit` | Inherit the model version or specify a pinned version |
| `max_length` | `null` | Positive integer; uses the backend context length when omitted |
| `padding_side` | `right` | `left`, `right` |
| `truncation_side` | `right` | `left`, `right` |

### Other Model Settings and Additional Models

| Model field | Default | Allowed values and behavior |
|---|---|---|
| `trust_remote_code` | `false` | Boolean; allow custom code from model repositories |
| `config_overrides` | `{}` | Known model configuration fields → bool/int/float/string, depending on backend construction |
| `attention_implementation` | `null` | `eager`, `sdpa`, `flash_attention_2`; Transformers only |
| `layer_norm_implementation` | `native` | `native`, BERT-specific `legacy_tf`; non-native modes are Transformers only |

`environment.models` defaults to `{}`; each entry uses the same fields as `model`.
Additional models must share the default model's resolved tokenizer fingerprint.

### Data Versions, Pairing, and Encoding

| Data field | Default | Allowed values and behavior |
|---|---|---|
| `revision` | `null` | Data source version string |
| `checksum` | `null` | `sha256:<64 hexadecimal digits>`; verifies source-file bytes |
| `split` | `null` | Version metadata; JSON/JSONL loaders do not filter by it. Use separate files for different splits |
| `pairing` | `null` | `{mode: paired, fields: [positive, negative]}` or `{mode: labeled, field: label}` |
| `tokenization.special_tokens` | `tokenizer_default` | `tokenizer_default`, `none` |
| `tokenization.padding` | `none` | `none`, `max_length` |
| `tokenization.overflow.mode` | `error` | `error`, `truncate`, `chunk` |
| `tokenization.overflow.overlap_tokens` | `0` | Nonnegative integer; used by chunk mode and must be below the effective maximum length |

The two distinct paired fields must be mapped and present in the same record; labeled marks classes without automatic pairing.
`groups` values may be strings, integers, or booleans.
Plain-text encoding handles `input`; paired encoding handles each member separately. Fields such as `target` are handled by consuming operators.
Place pretokenized `input_ids` and `attention_mask` at record top level and explicitly retain them in field mappings;
do not use a `token_ids` loader. Each paired member may be text, an integer ID array, or
an object containing `input_ids`, optionally with its own mask and spans. Pretokenized members retain their IDs directly,
without retokenization; paired records must not also specify top-level IDs/masks.
See [paired pretokenized inputs](resources.md#paired-pretokenized-inputs) for complete rules;
see [plain pretokenized inputs](resources.md#pretokenized-data-and-exact-token-budgets) for precedence of the legacy `text` field in `score_model`.
Each input must satisfy the selected operator's chunking requirements;
operators such as second-moment computation require one window per record, so split long texts into independent records first.
See [pretokenized data](resources.md#pretokenized-data-and-exact-token-budgets) for an exact token-budget example.

### External Assets

`environment.assets` defaults to `{}`. Declare it only when loading templates, statistics, directions, or scorers from files.

| Asset field | Required | Type and default |
|---|---|---|
| `kind` | Yes | Type string accepted by the operator, such as `ActivationSecondMoment` or `PromptTemplateSet` |
| `source` | Yes | Local file path |
| `revision` | No | Defaults to `null`; source version string |
| `checksum` | No | Defaults to `null`; source-file SHA-256 |

The consuming operator defines the content format; see [additional assets](resources.md#additional-assets).

### Other Runtime Settings

| Runtime field | Default | Allowed values and behavior |
|---|---|---|
| `default_batch_size` | `1` | Positive integer |
| `num_workers` | `0` | Nonnegative integer |
| `deterministic` | `false` | Boolean; request deterministic computation |
| `allow_network` | `false` | Boolean; permit network access for model/tokenizer loaders, without automatically downloading data |
| `parallel` | `null` | `{mode: data_parallel, devices: [cuda:0, cuda:1]}`; at least two distinct devices of the same type |

With multiple devices, `runtime.device` must be `auto` or an unindexed device type. Production devices are CUDA/NPU;
CPU indices are for testing. See [Devices and Multi-GPU](devices.md#single-node-multi-device-execution) for launch and merge rules.
See [version compatibility](compatibility.md) for legacy parameters.
