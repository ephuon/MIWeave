# 设备与多卡

[English](devices.md) | [中文](devices_ZH.md)

通过 `environment.runtime.device` 选择运行设备。可选值为 `auto`、`cpu`、
`cuda`/`cuda:N`、`xpu`/`xpu:N`、`npu`/`npu:N`、`mps`。
`auto` 优先选择可用的 CUDA、XPU、NPU、MPS，最后使用 CPU。
显式选择不可用设备会在预检时报错，不静默改用 CPU。

```yaml
environment:
  runtime:
    device: cuda:0
    dtype: float32
```

这是配置片段，需放入完整实验 YAML。`dtype` 可选 `auto`、`float32`、
`float16`、`bfloat16`；具体支持取决于模型、算子和设备。
NPU 需要另行安装与 PyTorch/CANN 匹配的 `torch_npu`。
CUDA、NPU 等加速器还需要匹配本机框架和驱动；上面的设备名称是可配置选项，
不保证每个模型、算子和精度组合都能执行。CPU 安装流程见
[安装说明](../README_ZH.md#安装)。
模型加载成功不代表所选算子支持该模型组件，请先运行
`mi validate CONFIG.yaml --phase output`。

## 算子的运算位置

当前 64 个注册算子按是否需要基础模型计算分为两类。
46 个模型算子包含模型计算，会使用声明的模型设备；部分统计或求解仍在 CPU
进行。其余 18 个处理表格、向量或探针，不执行基础模型前向。
其中 `train_probe` 的默认 logits/Adam 分支与 scikit-learn 求解器在 CPU 上训练，
但 probabilities/Adam 分支会使用模型 runtime 的设备；不能将“不执行基础模型前向”
理解为“所有分支都在 CPU”。详见[探针设备与求解器](operators/probing/train_probe_ZH.md#训练规则)。

下列分类不表示每个算子支持所有设备、模型后端或精度组合。
选择前请查阅对应的[算子说明](operators/README_ZH.md)，并对自己的配置执行
`mi validate CONFIG.yaml --phase output`，检查资源、模型能力和设备条件。

## 模型算子（46 项）

| 算子 |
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

## 无需基础模型前向的算子（18 项）

| 算子 |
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

## 单机多卡

多卡数据并行需要显式开启，不根据可用设备数量自动启用：

```yaml
environment:
  runtime:
    device: cuda
    parallel:
      mode: data_parallel
      devices: [cuda:0, cuda:1]
```

NPU 使用 `device: npu` 和 `devices: [npu:0, npu:1]`。
设备列表至少包含两个设备，索引不能重复，类型必须一致；
`runtime.device` 必须是 `auto` 或相同的无索引设备类型。
CPU 日常运行使用单设备配置，无需填写 `parallel`。

按普通方式运行 `mi run CONFIG.yaml`，toolkit 会启动一个本地 worker 对应
每个设备。如果由外部启动器提供完整的 `RANK`、`LOCAL_RANK`、`WORLD_SIZE`，
则使用这些进程；world size 和 local rank 必须与 YAML 配置一致。
当前不支持多机或弹性启动。

每条记录按 `sha256(str(record_id)) % world_size` 分配，最终结果由 rank 0
按原数据集顺序合并。空分片是合法的。只有 rank 0 写入缓存、结果和 manifest，
不会每个设备各自生成一份最终输出。算子按各自声明的并行策略执行，
并非每种操作都简单拆成独立记录。

运行清单中的 `parallel_execution` 记录实际启动方式、设备列表、world size
及步骤策略。多卡缓存按 world size 隔离；省略 `parallel` 使用单设备行为。
结果和缓存位置见 [使用指南](execution_ZH.md#结果与缓存)。
