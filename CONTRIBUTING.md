# Contributing

[English](CONTRIBUTING.md) | [中文](CONTRIBUTING_ZH.md)

For everyday use, see the [README](README.md) and [user guide](docs/usage.md).
This page covers code changes and contributions.

## Development Environment and Checks

The reference environment uses Python 3.11 on CPU. Install from the repository root:

```bash
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,resources]" -c .github/ci-constraints.txt
```

Before submitting, run:

```bash
python -m pytest
ruff check .
python -m mypy src/mi
python -m build
python -m twine check --strict dist/*
python .github/scripts/check_distribution.py dist
```

Default tests use small offline models without downloads or GPUs; CPU multiprocessing tests require local sockets.
Hardware tests require matching devices. Do not remove assertions or add skips to make checks pass.

## Change Requirements

- Keep configurations, ports, parameters, algorithms, model state, and documentation consistent; update positive, negative, and cleanup tests.
- Parameter definitions live in `src/mi/operators/<category>/<operator>/params.py`; implementation and declaration live in
  `operator.py` and `spec.py` in the same directory. Shared foundations belong in `operators/shared/`; avoid duplicate definitions.
- Reject unknown configurations and parameters; do not implicitly guess layers, token spans, resources, or scientific variants.
- Preserve public compatibility exports. When changing stable behavior, record design decisions, compatibility analysis, and version decisions,
  and provide migration instructions as described below. See [compatibility](docs/compatibility.md) for user-visible behavior.
- Do not rewrite historical snapshots or mappings in `tests/fixtures/refactor_stage2/` to accommodate the implementation.
- When moving YAML files, preserve the actual resolved resources, caches, and outputs.

Commit descriptions should explain the problem, resulting behavior, and validation. GitHub Actions runs static checks,
the complete default test suite, builds, and CLI verification in an independent installation; it does not automatically publish packages or run paper experiments.

## Compatibility and Version Requirements

Compatible updates may add optional fields or operators without changing existing field defaults.
Protected behavior includes configuration and references, relative path bases, layer and token coordinates, parameter semantics, port types,
cumulative validation, model loading and modification, public parameters and assets, numerical behavior and state restoration, result provenance and caching,
derived-model bundles, device capabilities, and single-node multi-device execution. Moving documentation or splitting source directories does not itself change these behaviors.

Incompatible changes require migration instructions and a new Core or artifact schema version.
When implementation or cache identity changes, update the corresponding implementation version to prevent reuse of stale results.
Complete compatibility analysis and define a migration policy before removing old parameter names. Mappings to canonical names appear in
the [user compatibility guide](docs/compatibility.md#legacy-parameter-names).
Record design decisions, compatibility analysis, and version decisions, and update tests and user documentation together.
Continue maintaining compatibility exports from `mi.operators.paper` and `mi.operators.params`.

## Operator Responsibilities and Shared Results

New or split operators need a distinct operation, inputs, and reusable outputs.
For example, `select_unit_score_contrast` computes an ordered difference between two identically structured score tables and immediately selects units;
no independent consumer currently needs the complete difference table, so do not extend public asset structures merely to split steps.
Candidate construction and selection in `select_contrastive_direction` share the model, target, filtered data, and
candidate tensors. Splitting them must preserve scoring, filtering, and provenance, while accounting for candidate-grid storage costs.
`project_vocabulary` must manage the final norm, output head, and temporary full-vocabulary tensors under the same model identity,
avoiding incompatible components and unnecessary storage of full vocabulary distributions.

When capture, coordinate resolution, intervention, and temporary state share a forward pass or generation,
preserve complete lifecycles and exception cleanup before splitting them. ACDC/EAP graph state, activations, gradients, and scorers
must use consistent model, data, and target identities. Long-sequence outlier statistics should avoid persisting complete activations.
Projection plans must declare direction, target, and schedule together. Text-classification scorer templates, parsing, and
postprocessing must share one identity. Complete residual-writer orthogonalization requires preflight checks of every writer and alias;
parameter updates covering only some components are insufficient. Extend public parameter coordinates before evaluating a shared update path.

## Documentation and Check Records

`docs/` serves users and covers installation, resource preparation, parameters, execution, results, and troubleshooting.
Keep computation rules, supported coverage, and limitations affecting parameter choices or result interpretation in the corresponding feature documentation.
Development setup, checks, design constraints, and contribution workflows belong here; experiment-specific preparation belongs in
`reproduce/<method>/README.md`.

GitHub Actions runs checks on pushes, pull requests, and manual dispatch.
Build checks verify dependency constraints, metadata, licensing, and CLI entry points, and run the quickstart outside the repository.
CI installs the built wheel into a separate virtual environment and runs the quickstart outside the checkout.
That environment uses `--system-site-packages` and installs the wheel with `--no-deps`, reusing dependencies already installed in CI; this is not a fully isolated dependency installation test.
Retain certificate verification for network downloads.
Record the environment, commands, and results in commit descriptions or check reports. Historical test counts, timings, and experiment progress
do not need separate maintenance in user documentation. Passing tests and small runs do not establish paper-scale effectiveness.

## Documentation Languages and Naming

Maintain user documentation in pairs: English uses the original `.md` filename, and Chinese uses `_ZH.md` in the same directory (for example, `usage.md` and `usage_ZH.md`). Use the uppercase suffix consistently, including `README_ZH.md`.
Place `English | 中文` links immediately below the title. Other documentation links should stay in the current language and use that page's actual heading anchors.
Update both versions together, preserving parameter names, defaults, executable code, configuration values, sample data, resource revisions, checksums, and implementation limitations. Translate explanatory comments and diagrams; keep English examples independently readable and retain multilingual sample text unchanged. Use English placeholder identifiers in both versions and explain their replacements in the surrounding prose. Do not translate executable identifiers or change example behavior.
The documentation contract tests check paired pages, links, anchors, executable examples, and operator interfaces in both languages, and detect untranslated English explanations inside code blocks. Renamed pages do not retain legacy filename or anchor aliases; update incoming repository links when renaming them.
