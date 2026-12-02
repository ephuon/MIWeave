# `reft.train_intervention`

[English](reft_train_intervention.md) | [中文](reft_train_intervention_ZH.md)

Train LoReFT representation interventions and construct a model for subsequent steps.

## Minimal Usage

data has full prompt+completion single-window inputs with exactly one prompt_span and ≥1 subsequent completion token. Use contiguous unpadded layouts. Backends: toy/transformers.

**Current limitation:** share_across_positions/dropout do not change behavior; declared paper_balanced_truncate actually truncates prefix-first. drop_last scheduling still estimates original record counts, potentially affecting learning-rate trajectories. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/pyreft_loreft/pyreft_loreft.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: train_loreft
  operator: reft.train_intervention
  inputs:
    data: $env.data.instruction_train
  params:
    layers:
    - 15
    rank: 4
    positions:
      prefix_count: 0
      suffix_count: 1
      short_prompt_policy: paper_balanced_truncate
    epochs: 100
    learning_rate: 0.004
    batch_size: 10
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `intervention` | `RepresentationIntervention` | Yes; see task-specific differences below |
| `model` | `ModelHandle` | Yes; see task-specific differences below |

intervention is RepresentationIntervention with per-layer rotation/learned_source/bias, positions, epoch_losses; model is derived ModelHandle with persistent LoReFT overlay for compatible generation/scoring.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Modifies weights or trains representation interventions on an independent copy, returning a derived `model` while retaining the base model. See persistence details below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `method` | `"loreft"` | `"loreft"` | Fixed loreft: train low-rank affine representation interventions. |
| `component` | `"layer.output"` | `"layer.output"` | Fixed to layer.output. |
| `layers` | list[integer; ≥0] | Required | Nonempty distinct nonnegative block indices. |
| `rank` | integer; >0 | Required | Positive rank, at most hidden size. |
| `positions` | `ReFTPositionsParams` object (see nested definitions) | `{"prefix_count":1,"suffix_count":1,"short_prompt_policy":"paper_balanced_truncate"}` | prefix_count/suffix_count object for prompt-end intervention counts, at least one positive; nested details below. |
| `share_across_positions` | boolean | `false` | Ignored; each layer has one shared overlay, regardless of true/false, without per-position parameter sets. |
| `dropout` | number; ≥0.0; <1.0 | `0.0` | Ignored; no overlay dropout is injected. |
| `epochs` | integer; >0 | Required | Complete training epochs. |
| `learning_rate` | number; >0.0 | Required | Overlay AdamW learning rate. |
| `batch_size` | integer; >0 | `4` | Does not batch forwards; training is per record. Only affects dropped trailing records with drop_last:true. |
| `gradient_accumulation_steps` | integer; >0 | `1` | Records per accumulated update; incomplete final groups still divide loss by the full count. |
| `weight_decay` | number; ≥0.0 | `0.0` | AdamW weight decay. |
| `adam_beta1` | number; >0.0; <1.0 | `0.9` | Adam first-moment coefficient (0,1), below beta2. |
| `adam_beta2` | number; >0.0; <1.0 | `0.999` | Adam second-moment coefficient (0,1). |
| `adam_epsilon` | number; >0.0 | `1e-08` | Positive Adam numerical-stability constant. |
| `warmup_ratio` | number; ≥0.0; <1.0 | `0.0` | Warmup fraction [0,1) of planned updates, floored to steps. |
| `lr_scheduler` | `"linear"` | `"linear"` | Fixed linear: warmup then linear decay. |
| `max_grad_norm` | number; >0.0 | `1.0` | Maximum gradient norm clipped before updates. |
| `shuffle` | boolean | `true` | true shuffles each epoch with a derived seed; false preserves order. |
| `drop_last` | boolean | `false` | true truncates each epoch to a batch_size multiple; dropping all records fails. Processing remains per record. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `ReFTPositionsParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `prefix_count` | integer; ≥0 | `1` | Nonnegative prompt-prefix count; cannot both be 0 with suffix_count. |
| `suffix_count` | integer; ≥0 | `1` | Nonnegative prompt-suffix count; overlaps with prefix are deduplicated. |
| `short_prompt_policy` | `"paper_balanced_truncate"` | `"paper_balanced_truncate"` | Only paper_balanced_truncate is declared; actual positions prioritize prefix then fill nonoverlapping suffix, without balanced allocation. |

### Execution Rules and Combination Constraints

Freezes base weights and trains per-layer overlays. Positions take prefix_count first, then deduplicated suffix_count; short prompts truncate prefix-first. Loss covers every physical position after prompt.end, without target_span cropping.

### Method References

[*ReFT: Representation Finetuning for Language Models*](https://arxiv.org/abs/2404.03592); [`dafd0995a366d7b47160a337dcc388eda7431821`](https://github.com/stanfordnlp/pyreft/commit/dafd0995a366d7b47160a337dcc388eda7431821). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/training/reft/operator.py](../../../src/mi/operators/training/reft/operator.py); [src/mi/operators/training/reft/params.py](../../../src/mi/operators/training/reft/params.py); [src/mi/operators/training/reft/spec.py](../../../src/mi/operators/training/reft/spec.py).
