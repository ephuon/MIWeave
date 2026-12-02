# Your First Run

[English](README.md) | [中文](README_ZH.md)

This example uses the included toy model and 8 JSONL records in three steps:
capture layer-0 last-valid-token activations, train label probes, and report information scores.
It requires neither model downloads nor GPU and is not a paper reproduction.

First follow [installation](../../README.md#installation), then run from repository root:

```bash
mi validate examples/quickstart/experiment.yaml --phase output
mi run examples/quickstart/experiment.yaml
```

Successful preflight prints `valid`. The first run shows progress and ends with output like:

```json
{"cache_hits": 0, "manifest": ".../examples/quickstart/runs/<run_id>/manifest.json", "run_id": "<run_id>"}
```

Results are stored in `examples/quickstart/runs/<run_id>/`:

```text
manifest.json
outputs/
    000.json
```

`000.json` is the final information report; `manifest.json` records configuration, steps, and provenance.
Values demonstrate the workflow, not scientific conclusions about real models. Repeated runs may reuse
`examples/quickstart/.mi_cache/`; command output `cache_hits` counts reused steps.

## Adapt It to Your Experiment

In data, `prompt` is input text, `label` probe label, `task` group field, and `id` must be unique.
Copy the entire example directory, retaining YAML/`data/prompts.jsonl` relative locations, then change model,
data, layers, and parameters. For real models, specify sources/versions using [models and resources](../../docs/execution.md#paths-and-resources)
and pass complete preflight checks first.

See [experiment.yaml](experiment.yaml) for configuration and [prompts.jsonl](data/prompts.jsonl) for data.
See [configuration reference](../../docs/core_ir.md) for fields and [operator index](../../docs/operators/README.md) for other methods.
