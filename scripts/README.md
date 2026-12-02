# Shared Utilities

[English](README.md) | [中文](README_ZH.md)

Utilities here support different models, datasets, and experiments. Currently includes
[`resources/download.py`](resources/download.py) for downloading/verifying files and pinned model versions.
See [resource tools](../docs/resources.md) for complete commands. Run from repository root:

```bash
python -m scripts.resources.download --help
```

Paper-specific preparation belongs in `reproduce/<method>/prepare_data.py`,
maintained with its documentation/settings; see the [experiment index](../reproduce/README.md).
New generic download/conversion tools may go here; experiment-specific data sources,
sample selection, and processing rules belong in their method directory.

These tools ship with the Git repository, not the separately installed Python package.
