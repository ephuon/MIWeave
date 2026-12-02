# Experiment Configurations

[English](README.md) | [中文](README_ZH.md)

39 YAML files are organized into 30 method directories. Choose a method, then check preparation coverage, model requirements,
and output interpretation. Replace recipe placeholders; format examples explain inputs and are not formal experiment data.

## Resource and Validation Conventions

1. Run README commands from repository root. Command arguments are relative to the working directory; YAML local
   paths are relative to the YAML file. Update paths explicitly when moving configurations.
2. Prepare JSON/JSONL using each method's field types/examples. `fields` maps operator fields → source columns;
   `groups` also reads source columns on its right side. Empty mapping `{}` is not an asset content format.
3. Replace model sources, pinned revisions, data/asset paths, and actual checksums. Reference-repository commits
   identify method versions without guaranteeing that the repository supplies recipe-named files. Historical synthetic material cannot replace paper data.
4. First run `mi validate CONFIG.yaml --phase static` for structure, then
   `mi validate CONFIG.yaml --phase output` for actual resources/model conditions, then `mi run CONFIG.yaml`.
   `mi inspect CONFIG.yaml --resolved` displays resolved paths without checking file existence.
   Use `mi validate CONFIG.yaml --phase resolve` to check resource existence, or `--phase output` for more complete preflight checks.
   Static success does not imply the recipe is runnable.
5. Read actual output formats on method/operator pages. Small runs do not verify paper conclusions;
   canonical and repository_variant are independent protocols, and passing one does not establish the other.

Use unique string/integer IDs; prepare labels, groups, spans, and candidates per consuming operators.
Each method's "Data Fields and Format Examples" gives source columns/types for current configurations. Spans use model-tokenizer
coordinates; do not copy example numbers onto real text. Render chat/prompt templates according to protocol,
then compute spans using the runtime tokenizer revision. See [Resource preparation](../docs/resources.md) for generic conversion examples.
See [Results and cache](../docs/execution.md#results-and-cache) for outputs and [devices](../docs/devices.md#single-node-multi-device-execution) for multiple devices.

## Preparation Tools and Coverage

Experiment-specific preparation programs live with method configurations and are uniformly named `prepare_data.py`.
Run `python -m reproduce.<method>.prepare_data --help` from repository root for arguments;
six entry points currently cover CAST, H-Neurons, Impact of Co-occurrence, Knowledge Circuits, sNeuron-TST,
and Language-Specific Neurons. See each README's "Data Preparation" section.
Generic download tools remain in [`scripts/resources/`](../scripts/README.md).

Preparation-command relative paths use the working directory, so first enter repository root,
then use `python -m ...` as above; do not enter method subdirectories and run `prepare_data.py` directly.
YAML relative paths still use the YAML directory; do not copy paths unchanged between the two.
For example, H-Neurons preparation uses `--records reproduce/data/h-neurons-records.jsonl`,
while `reproduce/h_neurons/h_neurons_repository_variant.yaml` specifies the same file as
`source: ../data/h-neurons-records.jsonl`. Alternatively use the same absolute path in both command and YAML.
Quote command path arguments containing spaces.

## Method Entry Points

Manual preparation means no dedicated program is included; use the method README and operator interfaces to prepare resources.
The six programs' input prerequisites/coverage follow; none automatically runs paper experiments:

| Method | Data preparation coverage |
|---|---|
| [acdc](acdc/README.md) | Manual preparation; see method page for fields/resources |
| [activation_additions](activation_additions/README.md) | Manual preparation; see method page for fields/resources |
| [activation_decoding](activation_decoding/README.md) | Manual preparation; see method page for fields/resources |
| [bias_neurons](bias_neurons/README.md) | Manual preparation; see method page for fields/resources |
| [caa](caa/README.md) | Manual preparation; see method page for fields/resources |
| [concept_depth](concept_depth/README.md) | Manual preparation; see method page for fields/resources |
| [conditional_activation_steering](conditional_activation_steering/README.md) | Script: reduced repository_variant from pinned upstream sources; requires local upstream checkout |
| [context_knowledge_probing](context_knowledge_probing/README.md) | Manual preparation; see method page for fields/resources |
| [dola](dola/README.md) | Manual preparation; see method page for fields/resources |
| [edge_attribution_patching](edge_attribution_patching/README.md) | Manual preparation; see method page for fields/resources |
| [false_refusal_mitigation](false_refusal_mitigation/README.md) | Manual preparation; see method page for fields/resources |
| [grokking_progress_measures](grokking_progress_measures/README.md) | Manual preparation; see method page for fields/resources |
| [h_neurons](h_neurons/README.md) | Script: 16 train/4 test repository_variant records; requires upstream files/local tokenizer |
| [harmfulness_refusal_separation](harmfulness_refusal_separation/README.md) | Manual preparation; see method page for fields/resources |
| [impact_of_cooccurrence](impact_of_cooccurrence/README.md) | Script: fixed facts/corpus subset for repository_variant; canonical statistics require separate preparation |
| [knowledge_circuits](knowledge_circuits/README.md) | Script: appends single-token answers to existing prompt-only pairs and generates spans; does not download paper data |
| [knowledge_neurons](knowledge_neurons/README.md) | Manual preparation; see method page for fields/resources |
| [language_specific_neurons](language_specific_neurons/README.md) | Script: organizes/encodes existing language texts; input requirements on method page |
| [llm_latent_language](llm_latent_language/README.md) | Manual preparation; see method page for fields/resources |
| [llmsknow](llmsknow/README.md) | Manual preparation; see method page for fields/resources |
| [massive_activations](massive_activations/README.md) | Manual preparation; see method page for fields/resources |
| [memit](memit/README.md) | Manual preparation; see method page for fields/resources |
| [persona_vectors](persona_vectors/README.md) | Manual preparation; see method page for fields/resources |
| [pyreft_loreft](pyreft_loreft/README.md) | Manual preparation; see method page for fields/resources |
| [refusal_direction](refusal_direction/README.md) | Manual preparation; see method page for fields/resources |
| [rome](rome/README.md) | Manual preparation; see method page for fields/resources |
| [safety_head_attribution](safety_head_attribution/README.md) | Manual preparation; see method page for fields/resources |
| [safety_neuron](safety_neuron/README.md) | Manual preparation; see method page for fields/resources |
| [sneuron_tst](sneuron_tst/README.md) | Script: converts existing id/text/style JSONL, encoding 1024 positions by method rules |
| [systematic_outliers](systematic_outliers/README.md) | Manual preparation; see method page for fields/resources |
