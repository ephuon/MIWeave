# Documentation

[English](README.md) | [中文](README_ZH.md)

New users should first complete [installation](../README.md#installation) and [their first experiment](../README.md#your-first-experiment).

| Task | Documentation |
|---|---|
| Configure or modify an experiment from scratch | [Configure experiments](usage.md): choose operators, prepare resources, write YAML, run, and read results |
| Start from an existing method | [Recipes and preparation status](../reproduce/README.md): method entry points, preparation scripts, and resources to prepare manually |
| Look up an operator interface | [Operator catalog](operators/README.md): inputs, outputs, parameters, actual algorithms, and limitations |
| Look up YAML fields, references, and defaults | [YAML configuration](core_ir.md) |
| Prepare models, data, or external assets | [Resource preparation](resources.md) |
| Look up device or single-node multi-device settings | [Devices and Multi-GPU](devices.md) |
| Inspect token activations and attention in a browser | [Model inspection WebUI](webui.md) |
| Look up paths, token coordinates, result formats, caches, or errors | [Execution, results, and troubleshooting](execution.md) |
| Migrate existing configurations or old parameters | [Versions and compatibility](compatibility.md) |
| Modify code and contribute | [Contributing](../CONTRIBUTING.md) |

The configuration tutorial explains the workflow; operator pages specify computation rules. Static validation does not execute steps;
cumulative `output` preflight checks actual resources and model conditions, but cannot replace paper-scale effectiveness validation.
