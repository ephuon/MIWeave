# Configure Experiments

[English](usage.md) | [中文](usage_ZH.md)

New users should first complete [installation](../README.md#installation) and the [toy first experiment](../README.md#your-first-experiment).
Start from an existing [method recipe](../reproduce/README.md), or follow this page to compose an experiment.

Begin with a defined task and proceed in order: choose operators, then prepare inputs and YAML.
The probing task below illustrates the workflow; choose your own operators/data in the same order.
Complete each draft before continuing; consult only chosen operators/current missing fields, without reading every document.

## 1. Choose Capabilities and Draw the Step Graph

Choose from the [operator capability overview](operators/README.md), then check input/output interfaces on relevant pages.
Connect steps through ports, executing in arrow order. For example: train a classifier on a layer's activations
and compare its information with a zero-input control:

```text
prompts ─→ capture.activations ─→ probe.predictions ─→ information.metrics
           capture_activations    train_probe          compute_v_information
```

capture, probe, and information are step IDs defined later; names after dots are output ports.
See [capture activations](operators/observation/capture_activations.md),
[train probes](operators/probing/train_probe.md),
and [information scoring](operators/probing/compute_v_information.md).

Complete this step with operators, connection order, and final outputs established; consult ports again only for uncertain connections.

## 2. Configure Everything Outside steps and Prepare Resources

For your task, derive a resource checklist from the graph and operator inputs:

| What to determine | Where to look and configure |
|---|---|
| Model and required backend | Operator applicability; fill `environment.model` |
| Fields, types, and constraints of each dataset | Consuming operator; prepare JSON/JSONL and fill `environment.data` paths/mappings |
| File input versus earlier output | Follow the graph; earlier computed results need no extra files |
| Execution device and result location | YAML reference; fill `environment.runtime` as needed |
| Which final results to save | Fill `outputs` from final graph ports |

Prepare actual files using [Resource preparation](resources.md), and use [YAML configuration](core_ir.md)
to fill `schema_version`, `experiment`, `environment`, and `outputs`.
Then fill `steps` in the next section. Tokenizer/assets can usually be omitted.

### Example: Prepare the Probing Task

Copy existing model declarations/data from repository root, preserving relative locations:

```bash
cp -r examples/quickstart my-study
```

This is the `my-study/experiment.yaml` skeleton. `steps: []` is only a placeholder;
complete the next section's steps before validation/execution. `outputs` already selects the graph's final output.

<!-- guide-environment -->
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
steps: []
outputs:
  - $steps.information.metrics
```

Uses built-in toy and 8 copied records, without model downloads. The source `prompt`
maps to `input`, `label` supplies class labels, and `task` maps to group `task_id`.
Each task needs ≥2 records per class; this example has four.

For your own experiment, prepare models/JSON/JSONL using [Resource preparation](resources.md), then use
[YAML configuration](core_ir.md) for sources, mappings, and devices.
Usually omit tokenizer to inherit from the model; prepare assets only when required by operators.
All YAML local relative paths use the YAML directory.

Complete this step with files/fields established and global settings plus unfinished `steps` saved.

## 3. Fill steps in Order

Operator pages provide required inputs, parameters, and examples. Insert these three list items into `steps` in order.
These step fragments cannot run independently.

First capture layer-0 last-valid-token activations from `prompts`:

<!-- guide-step -->
```yaml
- id: capture
  operator: capture_activations
  inputs: {data: $env.data.prompts}
  params:
    components: [layer.output]
    layers: [0]
    tokens: {position: last}
```

Next reference the first step's `activations` and train a zero-input control.
`group_by` uses the declared data group name:

<!-- guide-step -->
```yaml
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
```

Finally reference probe `predictions` and compute information. Here `0.01` explicitly selects
probability shifting; standard information uses default `0`, defined on the operator page.

<!-- guide-step -->
```yaml
- id: information
  operator: compute_v_information
  inputs: {predictions: $steps.probe.predictions}
  params: {probability_offset: 0.01}
```

The default model is supplied automatically where needed. See reference rules in
[Steps and references](core_ir.md#steps-and-references) and the complete [quickstart YAML](../examples/quickstart/experiment.yaml).

Complete each step in connection order, with final references pointing to actually enabled ports.

## 4. Validate, Run, and View Results

```bash
mi validate my-study/experiment.yaml --phase static
mi validate my-study/experiment.yaml --phase output
mi run my-study/experiment.yaml
```

`static` checks operators, parameters, and references; `output` continues through resources, models, and outputs,
potentially loading models. Preflight does not execute steps or create cache/result directories.
`mi run` validates again and executes. On failure, use error `step_id`, `field_path`,
and `record_id` to locate corrections.

Success includes `manifest`, `run_id`, and `cache_hits`. Example results reside in
`my-study/runs/<run_id>/outputs/000.json`. In `manifest.json`, `manifest["outputs"]` maps output references
to complete serialized Artifact objects; each object's `storage_location` gives the corresponding output JSON file path.
Repeated execution may hit caches. Toy values check the workflow;
replace model/data for real tasks.

## Look Up Specific Questions as Needed

| Question | Reference |
|---|---|
| Global fields, references, and defaults | [YAML configuration](core_ir.md) |
| Preparing models, data, and pretokenized files | [Resource preparation](resources.md) |
| An operator's parameters or result fields | [Operator catalog and detailed interfaces](operators/README.md) |
| Paths, token coordinates, caches, reading results, or errors | [Execution, results, and troubleshooting](execution.md) |
| Preparing experiments from existing methods | [Recipes and data preparation status](../reproduce/README.md) |

Use the reported step, field, and record to find the relevant section, correct it, and revalidate; rereading all documentation is unnecessary.
