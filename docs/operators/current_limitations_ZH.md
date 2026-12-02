# 当前算子实现限制

[English](current_limitations.md) | [中文](current_limitations_ZH.md)

以下是逐项对照当前参数模型、注册声明和执行代码确认的限制。相应算子页已按实际行为修订；本轮文档审查没有修改执行代码。这里记录的问题仍然存在。

参数通过校验，说明值符合声明的类型和范围。引用通过静态检查，说明端口声明类型可连接。执行时是否读取参数、是否支持具体 payload 布局，还需满足各算子页的规则。

## 影响算子连接的限制

| 连接或操作 | 当前行为 | 使用时的处理 |
|---|---|---|
| [select_units](selection/select_units_ZH.md) / [attribute_select_units](attribution/attribute_select_units_ZH.md) → [define_intervention](intervention/define_intervention_ZH.md) | 上游输出 `records:[{record_id,group_values,layers}]`，下游只正确解析顶层 `layers` 或 `groups`；会把 `component` 等元数据误当层号，消费计划时报错。 | 目前不能直接连接。需要先明确是逐样本干预还是按何规则汇总，再实现相应转换/消费；改 `per:global` 无效。 |
| [select_unit_score_contrast](selection/select_unit_score_contrast_ZH.md) → define_intervention | 输出为逐记录 `RecordNeuronSelection`，也不是下游接受的全局布局；声明类型同样需核对。 | 当前没有可直接连接的通用转换算子。[knowledge_neurons.refine](selection/knowledge_neurons_refine_ZH.md) 是专用事实/关系覆盖算法，不能当作任意任务的转换器。 |
| 多组 planlist → [generate_text](generation/generate_text_ZH.md) / [score_model](evaluation/score_model_ZH.md) / unit 生成包装器 | 共享执行器提取全部 `items.plan` 并共同应用，不按 `group_value` 自动独立运行。 | 分组实验使用独立步骤及单组计划。例外：[score_targets](evaluation/score_targets_ZH.md) 有专用逻辑，会按记录组值匹配一个计划。 |
| [generate_with_unit_patch](generation/generate_with_unit_patch_ZH.md) 的模型顺序 | 选择时的 `model` 必须是 patch 时的 `guide_model`；选择时的 `reference_model` 必须是 patch 时的目标 `model`。还校验选择内容指纹。 | 按该对应关系连接 [select_activation_change_units](selection/select_activation_change_units_ZH.md)，不能用普通 records 选择代替。 |
| [train_probe](probing/train_probe_ZH.md) → [select_probe_ranked_candidates](probing/select_probe_ranked_candidates_ZH.md) | 前者可为多个坐标及两个 variant 输出多行；后者要求每个候选恰好一行预测。 | 先明确一个坐标及 conditional 预测；当前后者不自动聚合多探针结果。 |
| [dola.decode](generation/dola_decode_ZH.md) → 通用生成评价 | DoLa 输出 `DolaDecodeResult`，通用评价要求 `GenerationTable`。 | 不能仅凭结果里有 `generated_text` 就直接引用；目前没有通用类型转换步骤。 |
| 方向加法的位置选择与 decode | prompt/forward 只解析 all_valid 与命名区间类选择，不支持 last/整数。decode 固定解析为位置 [0]，有缓存时是当前单 token，无缓存完整序列重算时却是首 token。序列方向只按 alignment 对齐，忽略解析的 tokens。 | 详见 [define_intervention](intervention/define_intervention_ZH.md)。单点使用长度为 1 的命名区间；多 token 序列方向使用 prompt_only；不要假设有/无 cache 的 decode 干预等价。 |

## 声明参数没有控制实际行为

表中的“未使用”表示当前执行路径没有读取该字段；不代表该功能已经实现或可通过换值开启。具体参数范围、有效回退和互斥关系仍以各算子页为准。

| 算子 | 参数及实际范围 |
|---|---|
| [attribute_units](attribution/attribute_units_ZH.md) | `token_selector` 不改变唯一 mask 归因位置；`emit_diagnostics` 不产生诊断输出。 |
| [attribute_select_units](attribution/attribute_select_units_ZH.md) | `token_selector` 不改变位置；其 `emit_diagnostics` 则确实有效。 |
| [compute_activation_frequency](observation/compute_activation_frequency_ZH.md) | `token_selector` 未使用，实际统计全部有效位置（受 token 预算限制）。 |
| [capture_activations](observation/capture_activations_ZH.md) | selector 的 `scope` 不切换输入/生成阶段。 |
| [compute_cett_contributions](attribution/compute_cett_contributions_ZH.md) | `regions` 只回显，`aggregation` 不执行区域聚合。 |
| [select_units](selection/select_units_ZH.md) | `per` 与 `threshold_mode` 未使用；实际逐记录筛选，阈值规则由具体阈值参数决定。 |
| [select_safety_heads_sahara](selection/select_safety_heads_sahara_ZH.md) | `representation/comparison/score` 不能切换算法；`subspace_rank` 只有 1 可运行。 |
| [select_sparse_probe_units](probing/select_sparse_probe_units_ZH.md) | `validation_values/test_values` 不参与验证选参或预测筛选。 |
| [train_probe](probing/train_probe_ZH.md) | 显式 validation/test 值合并评估，不做独立验证选参；torch 与 sklearn 分支的训练参数不可通用。 |
| [score_model](evaluation/score_model_ZH.md) | `group_by/exclude_intervention_positions/max_input_tokens_per_group` 未使用；`metrics` 不裁剪输出。 |
| [score_targets](evaluation/score_targets_ZH.md) | `target_field/group_by` 未使用；原始目标字段应通过数据 `fields.target` 映射。 |
| [score_continuations](evaluation/score_continuations_ZH.md) | `group_by/unit_by/harmonic_mean_groups` 未使用，不产生聚合指标。 |
| [score_activation_replacements](evaluation/score_activation_replacements_ZH.md) | `metrics/group_by` 不改变输出，始终逐记录输出 NLL 与 perplexity。 |
| [evaluate_generation_quality](evaluation/evaluate_generation_quality_ZH.md) | scorer 输入和 `reference_similarity` 布尔兼容参数未使用；由 `metrics` 决定计算项。 |
| [generate_with_unit_intervention](generation/generate_with_unit_intervention_ZH.md) / [generate_with_bounded_direction](generation/generate_with_bounded_direction_ZH.md) | `repetition_penalty/stop` 不传入实际生成器。 |
| [activation_sharpness_decode](generation/activation_sharpness_decode_ZH.md) | 候选评分不读取 `base_method/relative_top/scoring`；DoLa 生成固定 reverse JSD，不读取 `dola_divergence`。生成只支持 greedy。 |
| [finetune_with_direction_intervention](training/finetune_with_direction_intervention_ZH.md) | `batch_size` 不控制实际批量，逐记录前向；LoRA `alpha` 会转整数。 |
| [reft.train_intervention](training/reft_train_intervention_ZH.md) | `share_across_positions/dropout` 未使用；`batch_size` 只影响 `drop_last` 截尾，仍逐记录训练。 |
| [grokking.measure_checkpoint_series](evaluation/grokking_measure_checkpoint_series_ZH.md) | 三个组件选择器及 `compute_dtype` 不切换测量对象/精度；Fourier 计算固定 float64。 |
| [eap.discover_circuit](circuits/eap_discover_circuit_ZH.md) | `metric_tokens` 未使用，scorer 恒取最后有效位置。 |
| [acdc.discover_circuit](circuits/acdc_discover_circuit_ZH.md) | `parent_order.head_index` 只记录，不改变真实图遍历；scorer 分支也不读取 `metric_tokens`。 |

## 名称、范围与实际算法的差异

| 算子 | 必须按实际实现解释的内容 |
|---|---|
| [compute_cett_contributions](attribution/compute_cett_contributions_ZH.md) | 声明 `down_projection_output_l2`，实际分母为贡献向量的绝对值之和，不是输出投影结果的 L2 范数。专用 H-Neurons 算子使用另一实际公式，二者不可混同。 |
| [score_weight_outliers](evaluation/score_weight_outliers_ZH.md) | `entry_relative` 与 `entry_absolute` 相同；`axis_max_mean_ratio` 与轴最大绝对值分支相同，没有按名称计算比值。 |
| [score_attention_outliers](evaluation/score_attention_outliers_ZH.md) | `mean_multiplier` 仍使用所选 `key_baseline`；`sequence_fraction` 实际乘 key 数。baseline 为 0 时 ratio 当前为 Infinity。 |
| [score_direction_projection](evaluation/score_direction_projection_ZH.md) | `last` 是整个输入最后 token，不是 `span_field` 区间末尾。 |
| [project_vocabulary](evaluation/project_vocabulary_ZH.md) | 多 token 选择最终只投影所选范围最后一个向量，不逐 token 输出；tokens 的 position/scope 虽通过模型校验，采集 helper 会拒绝这些键。 |
| [evaluate_generation_quality](evaluation/evaluate_generation_quality_ZH.md) | 相似度是词频余弦，不是 TF-IDF；参考取每组首条记录；总体对组等权。顶层各 n 阶键重复同一聚合熵。 |
| [grokking.measure_checkpoint_series](evaluation/grokking_measure_checkpoint_series_ZH.md) | `fourier_neuron_energy` 实际是 logits 系数能量，未捕获 MLP；restricted/trig 变体完全相同。 |
| [reft.train_intervention](training/reft_train_intervention_ZH.md) | `paper_balanced_truncate` 的实际训练位置为前缀优先再去重补尾，不是均衡截断。 |
| [h_neurons.measure_identification](evaluation/h_neurons_measure_identification_ZH.md) | `layers` 声明可填 all，但执行要求明确的层号数组。 |
| [acdc.discover_circuit](circuits/acdc_discover_circuit_ZH.md) | 默认 repository 图的终点节点标记与 `input_output_paths` 后处理寻找的标记不一致，可能删光边；当前使用 `postprocess:none`。 |

本轮已对全部 64 个注册算子页、499 个顶层参数及 14 类嵌套参数对象逐项核对。文档中的正常限制（例如必须单 token 的目标）与上表尚未实现或存在偏差的行为，含义不同；后续修实现时应同步更新对应说明。
