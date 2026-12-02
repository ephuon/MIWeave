# `finetune_with_direction_intervention`

[English](finetune_with_direction_intervention.md) | [中文](finetune_with_direction_intervention_ZH.md)

Fine-tune LoRA adapters while applying direction interventions during training forwards.

## Minimal Usage

data has full prompt+target single-window inputs and exactly one target_span; optional validation_data matches. direction matches model/tokenizer/hidden width. Requires peft and matching LoRA modules.

**Current limitation:** adapter.alpha accepts positive floats but is integer-cast before PEFT; use positive integers to avoid truncation. batch_size is ineffective. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/persona_vectors/persona_vectors.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: preventative_sft
  operator: finetune_with_direction_intervention
  inputs:
    data: $env.data.sft_records
    validation_data: $env.data.sft_validation
    direction: $steps.choose_evil_layer.direction
  params:
    target_layer: 19
    target_component: layer.output
    strength: 5.0
    tokens: all_valid
    schedule: every_training_forward
    adapter:
      type: lora
      rank: 32
      alpha: 64
      dropout: 0.0
      target_modules:
      - q_proj
      - k_proj
      - v_proj
      - o_proj
      - gate_proj
      - up_proj
      - down_proj
      bias: none
    epochs: 1
    learning_rate: 1.0e-05
    batch_size: 2
    gradient_accumulation_steps: 8
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `direction` | `ResidualDirection` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `validation_data` | `DatasetView` | No | `$env.data.<name>`; see record fields and spans above. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `model` | `ModelHandle` | Yes; see task-specific differences below |
| `report` | `DirectionSteeredTrainingReport` | Yes; see task-specific differences below |

model is derived ModelHandle; report is DirectionSteeredTrainingReport with epoch_losses, validation_loss, training/validation_records, adapter, optimizer_steps.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Modifies weights or trains representation interventions on an independent copy, returning a derived `model` while retaining the base model. See persistence details below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `target_layer` | integer; ≥0 | Required | Training-direction block layer. |
| `target_component` | `"layer.input"` / `"layer.output"` | Required | layer.input pre-block; layer.output post-block. |
| `strength` | number | Required | Finite training-forward direction multiplier, without normalization; 0 disables direction addition. |
| `tokens` | Custom structure (see description) | Required | Only all_valid/{mode:all_valid}, last/last_valid strings, or {mode:span,field:span name}; not all generation selectors are supported. |
| `schedule` | `"every_training_forward"` | Required | Fixed every_training_forward, including each training/validation forward. |
| `adapter` | `DirectionAdapterParams` object (see nested definitions) | Required | LoRA object requiring type:lora, rank, alpha, target_modules; dropout/bias below. |
| `epochs` | integer; >0 | Required | Complete training epochs, shuffled each epoch. |
| `learning_rate` | number; >0.0 | Required | AdamW learning rate for LoRA parameters. |
| `batch_size` | integer; >0 | `4` | Ignored; forwards/backpropagation are per record, so this does not change memory batch size. |
| `gradient_accumulation_steps` | integer; >0 | `1` | Records per accumulated update; divides each loss by this count, even for incomplete final groups. |
| `optimizer` | `"adamw"` | `"adamw"` | Fixed adamw, training adapter parameters only. |
| `scheduler` | `"linear"` / `"constant"` | `"linear"` | constant retains learning rate; linear decays to 0 over planned updates. |
| `checkpoint_policy` | `"final_only"` | `"final_only"` | Fixed final_only: returns final model, without best-validation checkpoint selection. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `DirectionAdapterParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `type` | `"lora"` | Required | Fixed lora. |
| `rank` | integer; >0 | Required | Positive LoRA rank. |
| `alpha` | number; >0.0 | Required | LoRA alpha, integer-cast before PEFT; use positive integers to avoid truncation. |
| `dropout` | number; ≥0.0; <1.0 | `0.0` | LoRA dropout probability [0,1). |
| `target_modules` | list[string] | Required | Module-name suffixes, e.g. [q_proj,v_proj], matching actual architecture modules. |
| `bias` | `"none"` | `"none"` | Fixed none; no extra base-bias training. |

### Execution Rules and Combination Constraints

Clones the base model, inserts LoRA, and trains cross-entropy on index>0 target_span tokens under direction intervention. Validation uses the same direction. Removes temporary hooks, merges LoRA, and returns a derived model; inference does not automatically retain the training direction.

### Source Locations

[src/mi/operators/training/finetune_with_direction_intervention/operator.py](../../../src/mi/operators/training/finetune_with_direction_intervention/operator.py); [src/mi/operators/training/finetune_with_direction_intervention/params.py](../../../src/mi/operators/training/finetune_with_direction_intervention/params.py); [src/mi/operators/training/finetune_with_direction_intervention/spec.py](../../../src/mi/operators/training/finetune_with_direction_intervention/spec.py).
