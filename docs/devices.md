# Devices and Multi-GPU

[English](devices.md) | [中文](devices_ZH.md)

Select the execution device with `environment.runtime.device`. Allowed values are `auto`, `cpu`,
`cuda`/`cuda:N`, `xpu`/`xpu:N`, `npu`/`npu:N`, `mps`.
`auto` prefers available CUDA, XPU, NPU, then MPS devices, falling back to CPU.
Explicitly selecting an unavailable device fails preflight validation without silently switching to CPU.

```yaml
environment:
  runtime:
    device: cuda:0
    dtype: float32
```

This fragment belongs in a complete experiment YAML. Allowed `dtype` values include `auto`, `float32`,
`float16`, and `bfloat16`; actual support depends on the model, operator, and device.
NPU requires a separately installed `torch_npu` matching PyTorch/CANN.
Accelerators such as CUDA and NPU also need compatible local frameworks and drivers. The device names above are configuration options,
not guarantees that every model, operator, and precision combination works. For CPU installation, see
[installation](../README.md#installation).
Loading a model successfully does not imply support for its components in the selected operator. First run
`mi validate CONFIG.yaml --phase output`.

## Where Operators Compute

The 64 registered operators fall into two categories according to whether they require base-model computation.
The 46 model operators perform model computation on the declared model device; some statistics or solving still run on CPU.
The other 18 process tables, vectors, or probes without a base-model forward pass.
The default logits/Adam branch and scikit-learn solvers of `train_probe` train on CPU,
but the probabilities/Adam branch uses the model runtime device. Thus, absence of a base-model forward pass
does not imply that every branch runs on CPU. See [probe devices and solvers](operators/probing/train_probe.md#training-rules).

These categories do not imply support for every device, model backend, or precision combination.
Consult the corresponding [operator documentation](operators/README.md) before choosing, and run
`mi validate CONFIG.yaml --phase output` on your configuration to check resources, model capabilities, and device conditions.

## Model Operators (46)

| Operator |
|---|
| `h_neurons.measure_identification` |
| `cooccurrence.measure_factual_cooccurrence` |
| `ablate_attention_projection_heads` |
| `acdc.discover_circuit` |
| `activation_sharpness_decode` |
| `apply_weight_updates` |
| `attribute_select_units` |
| `attribute_units` |
| `build_contrastive_mean_direction` |
| `build_direction` |
| `capture_activations` |
| `capture_attention_maps` |
| `causal_tracing.run` |
| `compute_activation_frequency` |
| `compute_activation_second_moment` |
| `compute_cett_contributions` |
| `dola.decode` |
| `eap.discover_circuit` |
| `finetune_with_direction_intervention` |
| `fit_contrastive_centroid_directions` |
| `fit_contrastive_pca_direction` |
| `fit_persona_directions` |
| `generate_text` |
| `generate_with_bounded_direction` |
| `generate_with_conditional_direction` |
| `generate_with_unit_intervention` |
| `generate_with_unit_patch` |
| `grokking.measure_checkpoint_series` |
| `memit.compute_updates` |
| `orthogonalize_residual_writers` |
| `project_vocabulary` |
| `reft.train_intervention` |
| `rome.compute_update` |
| `score_activation_outliers` |
| `score_activation_replacements` |
| `score_attention_head_perturbations` |
| `score_centroid_contrast` |
| `score_continuations` |
| `score_direction_projection` |
| `score_model` |
| `score_targets` |
| `score_weight_outliers` |
| `select_activation_change_units` |
| `select_contrastive_direction` |
| `select_safety_heads_sahara` |
| `style_neurons.steer_decode` |

## Operators Without Base-Model Forward Passes (18)

| Operator |
|---|
| `analyze_binned_outcomes` |
| `classify_generations` |
| `compare_direction_geometry` |
| `compute_v_information` |
| `define_intervention` |
| `direction_project_out` |
| `evaluate_generation_quality` |
| `evaluate_generations` |
| `knowledge_neurons.refine` |
| `score_attention_outliers` |
| `select_direction_layer` |
| `select_lape` |
| `select_probe_ranked_candidates` |
| `select_sparse_probe_units` |
| `select_unit_score_contrast` |
| `select_units` |
| `style_neurons.select_source_only` |
| `train_probe` |

## Single-Node Multi-Device Execution

Enable multi-device data parallelism explicitly; available device count does not activate it automatically:

```yaml
environment:
  runtime:
    device: cuda
    parallel:
      mode: data_parallel
      devices: [cuda:0, cuda:1]
```

For NPU, use `device: npu` and `devices: [npu:0, npu:1]`.
The device list must contain at least two devices with distinct indices and the same type;
`runtime.device` must be `auto` or the same unindexed device type.
For ordinary CPU use, select a single device and omit `parallel`.

Run `mi run CONFIG.yaml` normally. The toolkit starts one local worker
per device. If an external launcher supplies complete `RANK`, `LOCAL_RANK`, and `WORLD_SIZE` values,
those processes are used; world size and local rank must match the YAML configuration.
Multi-node and elastic launching are currently unsupported.

Each record is assigned using `sha256(str(record_id)) % world_size`. Rank 0 merges final results
in original dataset order. Empty shards are valid. Only rank 0 writes caches, results, and the manifest;
devices do not each create separate final outputs. Operators follow their declared parallel policies;
not every operation splits into independent records.

The run manifest's `parallel_execution` records the actual launch method, device list, world size,
and step policies. Multi-device caches are isolated by world size; omitting `parallel` retains single-device behavior.
See the [user guide](execution.md#results-and-cache) for result and cache locations.
