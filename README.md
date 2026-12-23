# MIWeave

[English](README.md) | [中文](README_ZH.md)

**Build mechanistic interpretability experiments with YAML.**

Choose a model, prepare data, and connect operators into experimental steps. MIWeave
brings activation analysis, attribution, steering, model editing, probing, evaluation,
training, and circuit discovery into a shared workflow.

[Your first experiment](#your-first-experiment) · [Operator catalog](docs/operators/README.md) ·
[Method recipes](reproduce/README.md) · [Documentation](#documentation)

## Table of Contents

- [Features](#features)
- [Supported Models and Backends](#supported-models-and-backends)
- [Supported Methods and Recipes](#supported-methods-and-recipes)
- [Requirements](#requirements)
- [Getting Started](#getting-started)
  - [Installation](#installation)
  - [MIWeave Agent Skill](#miweave-agent-skill)
  - [Your First Experiment](#your-first-experiment)
  - [Prepare Your Own Model and Data](#prepare-your-own-model-and-data)
  - [Run Your Own Experiment](#run-your-own-experiment)
  - [Results and Cache](#results-and-cache)
- [Devices and Multi-GPU](#devices-and-multi-gpu)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License](#license)
- [Acknowledgements](#acknowledgements)

## Features

- **Compose experimental steps:** Declare models, data, operators, and output references
  in YAML, and reuse intermediate results across steps.
- **64 operators across 11 categories:** Cover activation capture, unit attribution and
  selection, direction construction, generation interventions, weight editing, probe
  training, and result evaluation.
- **30 method directories and 39 recipe configurations:** Start from CAA, ROME, MEMIT,
  Knowledge Neurons, DoLa, ACDC, EAP, and other methods, adapting resources and settings
  to your task.
- **Pre-run validation:** Cumulative validation phases check configuration structure,
  references, resources, backend capabilities, and runtime conditions.
- **Traceable results and reusable computation:** Save run manifests and selected outputs,
  and reuse compatible step caches when configurations and resources match.
- **Multiple execution options:** Start offline with the toy model, run model experiments
  through Transformers or TransformerLens, and explicitly configure devices and
  single-node multi-device execution.

See the [operator catalog](docs/operators/README.md) and
[implementation limitations](docs/operators/current_limitations.md) for interfaces,
algorithms, and current execution boundaries.

## Supported Models and Backends

The current Transformers loader and adapters recognize the model families below.
Choose a backend with `environment.model.backend` and a model with `environment.model.source`.

| Model family or source | Backend | Support notes |
|---|---|---|
| GPT-2, GPT-J, GPT-Neo | `transformers` | Causal language models; available coordinates depend on the architecture. |
| Llama, Mistral | `transformers` | Causal language models, including supported grouped-query attention coordinates. |
| Phi, Gemma, Gemma 2, Qwen2 | `transformers` | Supported architecture identifiers: `phi`, `gemma`, `gemma2`, `qwen2`. |
| BERT | `transformers` | Masked language modeling, activation analysis, and probing; causal generation operators require another model family. |
| Local GPT-2 checkpoints | `transformer_lens` | Local conversion supports the standard GPT-2 layer/width combinations. Built-in tiny models and explicit configuration JSON are also available. |
| Built-in toy model | `toy` | Used by the quickstart to demonstrate the workflow without downloading model weights. |

Model loading and operator support are separate: an operator may require a particular
backend, component, attention implementation, or model architecture. For example,
Transformers attention-map capture currently supports Llama, Mistral, and Phi.
Check the relevant operator page and validate your configuration through `--phase output`.

Model sources, tokenizer inheritance, and offline loading are described in
[execution and resources](docs/execution.md#paths-and-resources).

## Supported Methods and Recipes

Use an existing recipe as a starting point, or assemble a new experiment from individual operators.

| Research task | Representative methods and entry points |
|---|---|
| Activation observation and statistics | [Massive Activations](reproduce/massive_activations/README.md), [Systematic Outliers](reproduce/systematic_outliers/README.md), [activation capture and moments](docs/operators/README.md#observation) |
| Unit attribution and selection | [Knowledge Neurons](reproduce/knowledge_neurons/README.md), [Language-Specific Neurons](reproduce/language_specific_neurons/README.md), [Safety Head Attribution](reproduce/safety_head_attribution/README.md) |
| Behavioral directions and interventions | [CAA](reproduce/caa/README.md), [Activation Additions](reproduce/activation_additions/README.md), [Refusal Direction](reproduce/refusal_direction/README.md), [Persona Vectors](reproduce/persona_vectors/README.md) |
| Knowledge editing | [ROME](reproduce/rome/README.md), [MEMIT](reproduce/memit/README.md) |
| Probing, decoding, and evaluation | [Context Knowledge Probing](reproduce/context_knowledge_probing/README.md), [LLMs Know](reproduce/llmsknow/README.md), [DoLa](reproduce/dola/README.md), [Grokking Progress Measures](reproduce/grokking_progress_measures/README.md) |
| Training and circuit discovery | [ReFT/LoReFT](reproduce/pyreft_loreft/README.md), [direction-intervention training](docs/operators/training/finetune_with_direction_intervention.md), [ACDC](reproduce/acdc/README.md), [EAP](reproduce/edge_attribution_patching/README.md) |

<details>
<summary>All 30 method directories</summary>

| Method | Recipe and preparation guide |
|---|---|
| ACDC | [acdc](reproduce/acdc/README.md) |
| Activation Additions | [activation_additions](reproduce/activation_additions/README.md) |
| Activation-Sharpness Decoding | [activation_decoding](reproduce/activation_decoding/README.md) |
| Bias Neurons | [bias_neurons](reproduce/bias_neurons/README.md) |
| Contrastive Activation Addition (CAA) | [caa](reproduce/caa/README.md) |
| Concept Depth | [concept_depth](reproduce/concept_depth/README.md) |
| Conditional Activation Steering (CAST) | [conditional_activation_steering](reproduce/conditional_activation_steering/README.md) |
| Context Knowledge Probing | [context_knowledge_probing](reproduce/context_knowledge_probing/README.md) |
| DoLa | [dola](reproduce/dola/README.md) |
| Edge Attribution Patching (EAP) | [edge_attribution_patching](reproduce/edge_attribution_patching/README.md) |
| False Refusal Mitigation | [false_refusal_mitigation](reproduce/false_refusal_mitigation/README.md) |
| Grokking Progress Measures | [grokking_progress_measures](reproduce/grokking_progress_measures/README.md) |
| H-Neurons | [h_neurons](reproduce/h_neurons/README.md) |
| Harmfulness–Refusal Separation | [harmfulness_refusal_separation](reproduce/harmfulness_refusal_separation/README.md) |
| Impact of Co-occurrence | [impact_of_cooccurrence](reproduce/impact_of_cooccurrence/README.md) |
| Knowledge Circuits | [knowledge_circuits](reproduce/knowledge_circuits/README.md) |
| Knowledge Neurons | [knowledge_neurons](reproduce/knowledge_neurons/README.md) |
| Language-Specific Neurons | [language_specific_neurons](reproduce/language_specific_neurons/README.md) |
| LLM Latent Language | [llm_latent_language](reproduce/llm_latent_language/README.md) |
| LLMs Know | [llmsknow](reproduce/llmsknow/README.md) |
| Massive Activations | [massive_activations](reproduce/massive_activations/README.md) |
| MEMIT | [memit](reproduce/memit/README.md) |
| Persona Vectors | [persona_vectors](reproduce/persona_vectors/README.md) |
| ReFT/LoReFT | [pyreft_loreft](reproduce/pyreft_loreft/README.md) |
| Refusal Direction | [refusal_direction](reproduce/refusal_direction/README.md) |
| ROME | [rome](reproduce/rome/README.md) |
| Safety Head Attribution | [safety_head_attribution](reproduce/safety_head_attribution/README.md) |
| Safety Neuron | [safety_neuron](reproduce/safety_neuron/README.md) |
| sNeuron-TST | [sneuron_tst](reproduce/sneuron_tst/README.md) |
| Systematic Outliers | [systematic_outliers](reproduce/systematic_outliers/README.md) |

</details>

The 39 YAML files describe experiment configurations. Prepare the required models, data,
and assets and replace revision/checksum placeholders before running them. Method pages
explain current implementation coverage; some methods provide both protocols close to the original
paper (canonical) and versions adapted for this repository (repository variants).
Small-scale runs check the workflow; paper-scale results require the corresponding experimental setup.

Some methods provide dedicated [data preparation scripts](reproduce/README.md#preparation-tools-and-coverage)
to convert specified source data into the format required by the experiment.

## Requirements

| Dependency | Declared version range | Reference CPU environment |
|---|---|---|
| Python | `>=3.11` | `3.11` |
| PyTorch | `>=2.6,<3` | `2.6.0` |
| Transformers | `>=4.57,<5` | `4.57.6` |
| TransformerLens | `==2.18.0` | `2.18.0` |
| NumPy | `>=1.26,<2` | `1.26.4` |
| PyArrow | `>=14,<26` | `25.0.1` |

See [pyproject.toml](pyproject.toml) for all dependencies and
[CI constraints](.github/ci-constraints.txt) for the pinned reference environment.
The installation commands below target Linux and CPU. The toy quickstart needs no GPU
or model-weight download. Real-model memory requirements depend on the model, sequence
length, operator, and precision. Accelerator environments need a matching PyTorch build
and drivers; Ascend NPU also requires a compatible `torch_npu` installation.
See [devices and parallel execution](docs/devices.md).

## Getting Started

### Installation

Install from source to get the example data, recipes, and resource tools alongside the package:

```bash
git clone --branch main --single-branch https://github.com/ephuon/MIWeave.git
cd MIWeave
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c .github/ci-constraints.txt
```

If CUDA, NPU, or another accelerator environment is already configured, use its matching
PyTorch installation and install the project with `python -m pip install -e .`.
The Python package provides the `mi` library and command-line entry point; examples,
resource scripts, and documentation are supplied by this Git repository.

### MIWeave Agent Skill

The [MIWeave Agent Skill](skills/miweave/SKILL.md) helps compatible coding agents
reproduce papers, design operators, and diagnose configs or runs. Copy the full
`skills/miweave/` directory from this checkout so its workflows, references, and
scripts travel together. Replace `/path/to/MIWeave` with the checkout path and
use the skills directory configured for your agent. These commands use
`.agents/skills`.

For **project-local installation**, run from the target project's root:

```bash
mkdir -p .agents/skills
cp -R /path/to/MIWeave/skills/miweave .agents/skills/
```

For **global installation** across your projects:

```bash
mkdir -p "$HOME/.agents/skills"
cp -R /path/to/MIWeave/skills/miweave "$HOME/.agents/skills/"
```

Ask your agent to use the `miweave` skill and provide the paper, proposed
operator, or failing YAML and error. The skill includes recipe metadata and
reference material for external projects. Its query helper uses Python 3.11+
and can read the bundled material on its own. Install MIWeave in the active
Python environment for live operator lookup and `mi` validation and execution.
In an external project, the operator design workflow produces a Spec Card and
explains how to implement it in a MIWeave source checkout.

From the target project, check a project-local installation with the following
command. For a global installation, use the script path under `$HOME/.agents/skills`.

```bash
python .agents/skills/miweave/scripts/query_miweave.py env
```

### Your First Experiment

Start with the included offline example to see how MI connects several operators into
one experiment. It uses a built-in **toy test model** and **8 labeled text records**,
with no model-weight download or GPU required.

The experiment has three steps:

| Step | Operator | What it does |
|---|---|---|
| `capture` | `capture_activations` | Extracts the activation vector of the last valid token at layer 0. |
| `probe` | `train_probe` | Trains a linear probe (classifier) on the activation vectors, with a zero-input control. |
| `information` | `compute_v_information` | Computes information scores from the probe predictions. |

Each step uses the preceding step's output:
**text → activation vectors → probe predictions → information scores**.
See [experiment.yaml](examples/quickstart/experiment.yaml) for the complete configuration.

After installation, run these commands from the repository root:

```bash
mi validate examples/quickstart/experiment.yaml --phase output
mi run examples/quickstart/experiment.yaml
```

The first command checks the configuration, data, and model requirements before execution,
printing `valid` on success. The second runs the experiment. Once it finishes, the CLI
reports `run_id`, `manifest`, and `cache_hits`. The final metrics for this example are
saved at `examples/quickstart/runs/<run_id>/outputs/000.json`.
See [Results and Cache](#results-and-cache) below to learn how to read the results and
why repeated runs may be faster. The [first experiment guide](examples/quickstart/README.md)
provides a complete walkthrough.

### Prepare Your Own Model and Data

After completing your first experiment, replace the built-in model and example data
with your own resources.

**Prepare a model.** For supported local Hugging Face models, the usual choice is the
`transformers` backend. The model directory should contain its configuration, complete
weights, and matching tokenizer files. For example:

```yaml
environment:
  model:
    backend: transformers
    source: /path/to/local-model
```

`source` is the path to the local model directory. If you use a Hugging Face model ID,
specify a fixed `revision`. By default, loading uses only local files or existing caches
and does not download resources automatically. Some GPT-2 models can also use the
`transformer_lens` backend, but local weight conversion has additional restrictions.
See [model preparation](docs/resources.md#prepare-models) and
[ModelScope snapshot checks](docs/modelscope_snapshots.md).

**Prepare data.** MI currently reads local JSON/JSONL files directly. JSONL stores one
JSON record per line. For example:

```json
{"id":"a1","prompt":"signal A?","label":"A","task":"one"}
```

Specify the file location and field mapping in YAML:

```yaml
environment:
  data:
    prompts:
      source: ./data/prompts.jsonl
      loader: jsonl
      fields: {id: id, input: prompt, label: label}
      groups: {task_id: task}
```

Here, `fields` maps the source `prompt` column to the `input` field required by the
operator and retains `id` and `label`. `groups` maps the source `task` column to the
group name `task_id`. **The operators consuming the data determine which fields are
required**; not every experiment needs `label` or `task`.

All local relative paths in YAML are resolved against **the YAML file's directory**.
Convert CSV, Parquet, or plain-text sources to JSON/JSONL first.
See [resource preparation](docs/resources.md) for detailed field requirements,
pretokenized inputs, and token-span rules.

### Run Your Own Experiment

Start from an existing [method recipe](reproduce/README.md), or copy the first experiment
and change its model, data, steps, and parameters. For example, create a separate study
directory from the repository root:

```bash
mkdir -p my-study/data
cp examples/quickstart/experiment.yaml my-study/experiment.yaml
cp examples/quickstart/data/prompts.jsonl my-study/data/prompts.jsonl
```

Then edit `my-study/experiment.yaml`. To use your own resources, update
`environment.model` and `environment.data` as described above. To change the research
task, choose operators from the [operator catalog](docs/operators/README.md) and update `steps`.

Each step uses `inputs` to access data or earlier steps' outputs. For example:

```yaml
- id: probe
  operator: train_probe
  inputs:
    activations: $steps.capture.activations
```

`$steps.capture.activations` means: use the `activations` result produced by the step
named `capture`. Check each operator's documentation for required inputs, parameters,
and supported models. When switching models, also check layer indices and supported components.

After editing, inspect and run the configuration from the repository root:

```bash
mi inspect my-study/experiment.yaml --resolved
mi validate my-study/experiment.yaml --phase output
mi run my-study/experiment.yaml
```

These commands **show the resolved configuration and paths**, **check the configuration
and resources before execution**, and **run the experiment**, respectively.
Follow the [configuration tutorial](docs/usage.md) to write a complete YAML configuration
from scratch.

### Results and Cache

**These features apply to every experiment executed with `mi run`, including your own.**

**Saving results.** Each successful run creates a separate result directory:

```text
<output_dir>/
└── <run_id>/
    ├── manifest.json
    └── outputs/
        ├── 000.json
        └── ...
```

- `manifest.json`: The run manifest, recording the configuration, step execution status,
  and output provenance.
- `outputs/`: The selected experiment results. Each JSON file contains the result type
  (`artifact_type`), actual data (`payload`), and other information.

Use top-level `outputs` in YAML to **select which results to save**, and
`environment.runtime.output_dir` to **choose where to save them**. For example:

```yaml
environment:
  runtime:
    output_dir: ./runs

outputs:
  - $steps.information.metrics
```

This fragment shows only the relevant fields and must be included in a complete
experiment configuration. If `output_dir` is omitted, MI defaults to
`runs/<experiment.name>/` under the YAML file's directory. Relative paths are resolved
against that directory. The `manifest` field printed at the end of the run gives the
exact path to its manifest.
The first experiment's final output is a `MetricTable`; its information scores and
other data are stored in `payload`. Open the corresponding `outputs/000.json` to view them.

**Automatic caching.** Before executing **each step**, MI checks for a reusable cache.
If the configuration, input resources, model, implementation version, runtime settings,
and other conditions match, and the cache is complete, MI loads the existing results
and skips that step's computation. This also works for experiments you write yourself,
**with no manual activation required**.

- The default cache directory is `.mi_cache/` under the YAML file's directory.
  Override it with `environment.runtime.cache_dir`.
- `cache_hits` reports how many steps reused cached results in the current run.
- Changing a step's parameters may cause affected steps to run again, while unaffected
  steps may still reuse cached results.
- Some runtime objects do not support caching, so cache hits are not guaranteed for every step.

Caches reduce repeated computation; **they are not the formal experiment outputs**.
When saving or sharing results, also retain referenced tensor files, derived models,
and other resources. Copying only `manifest.json` is not sufficient.
See [execution, results, and cache](docs/execution.md#results-and-cache) for storage formats,
provenance information, and retention rules.

## Devices and Multi-GPU

Select a device in `environment.runtime`. For example, this fragment selects the first CUDA device:

```yaml
environment:
  runtime:
    device: cuda:0
    dtype: float32
```

Configurable device names include `auto`, `cpu`, `cuda`, `npu`, `xpu`, and `mps`;
availability and operator support depend on the installed environment.
Single-node CUDA/NPU data parallelism is enabled explicitly in YAML with
`runtime.parallel.mode: data_parallel` and a device list. Launch it with the same
`mi run` command. See [devices and multi-GPU configuration](docs/devices.md#single-node-multi-device-execution)
for complete settings and execution boundaries.

## Documentation

Inspect token activations and attention with the optional English [WebUI](docs/webui.md).

Browse the [documentation index](docs/README.md)
or choose the guide that matches your task:

| Task | Guide |
|---|---|
| Configure an experiment from start to finish | [Configuration tutorial](docs/usage.md) |
| Look up YAML fields and step references | [Configuration reference](docs/core_ir.md) |
| Choose operators and check their interfaces | [Operator catalog](docs/operators/README.md) |
| Prepare models, datasets, and external assets | [Resource preparation](docs/resources.md) |
| Choose a paper method and prepare its inputs | [Method recipes](reproduce/README.md) |
| Configure accelerators and single-node parallelism | [Devices and multi-GPU](docs/devices.md) |
| Read results or troubleshoot validation and execution | [Execution, results, and troubleshooting](docs/execution.md) |
| Migrate configurations or check implementation boundaries | [Compatibility](docs/compatibility.md), [current limitations](docs/operators/current_limitations.md) |

## Contributing

Bug reports, documentation improvements, new operators, and method recipes are welcome.
For reports, include the configuration, error output, environment, and a small reproducer
when possible. Open an [issue](https://github.com/ephuon/MIWeave/issues) or follow the
[contribution guide](CONTRIBUTING.md) for development setup, checks, and compatibility requirements.

## License

MIWeave is licensed under the [MIT License](LICENSE).
External model weights, datasets, and reference implementations retain their respective licenses.

## Acknowledgements

MIWeave builds on [PyTorch](https://github.com/pytorch/pytorch),
[Transformers](https://github.com/huggingface/transformers),
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens),
[PEFT](https://github.com/huggingface/peft), and
[scikit-learn](https://github.com/scikit-learn/scikit-learn).
We thank the researchers and maintainers whose methods and implementations inform the
recipes. Each method page provides reference implementations and related resources.
