# 算子能力概要

[English](README.md) | [中文](README_ZH.md)

按任务选择算子；名称可直接填入 YAML 的 `operator`。下面只列能力，
输入、参数和用法请打开对应链接。配置顺序见[如何配置实验](../usage_ZH.md)。

每页先说明输入记录要求、可连接的实际输出和最小步骤，再列出全部顶层参数及嵌套对象。
参数表分别说明“允许填什么”和“每个值怎样影响执行”；默认值为声明原值，条件回退、别名和互斥组合另行说明。
层号通常从 0 开始；DoLa 的提前退出深度等例外，以具体页为准。token 选择器也不能跨算子照搬。

当前尚存的参数未生效、输出连接不兼容及算法偏差，见[当前实现限制](current_limitations_ZH.md)。
相应页面已说明实际行为；修正文档不表示这些实现问题已经修复。

## attribution

- [attribute_select_units](attribution/attribute_select_units_ZH.md)：对 masked-target 神经元归因，并直接筛选超过相对阈值的单元。
- [attribute_units](attribution/attribute_units_ZH.md)：计算 masked-target 概率对应的神经元归因或激活对照分数。
- [causal_tracing.run](attribution/causal_tracing_run_ZH.md)：破坏事实主体表示并恢复局部激活，测量事实回忆的因果效应。
- [compute_cett_contributions](attribution/compute_cett_contributions_ZH.md)：按当前逐 token 实现计算神经元贡献特征；区域聚合尚未执行。

## circuits

- [acdc.discover_circuit](circuits/acdc_discover_circuit_ZH.md)：通过逐边因果剪枝发现保留指定行为的稀疏电路。
- [eap.discover_circuit](circuits/eap_discover_circuit_ZH.md)：利用边归因补丁分数筛选模型计算图中的电路。

## directions

- [build_contrastive_mean_direction](directions/build_contrastive_mean_direction_ZH.md)：对成对文本或预分词输入的激活差取均值，提取行为方向。
- [build_direction](directions/build_direction_ZH.md)：从一对提示的 residual 激活差构造位置相关的干预方向。
- [fit_contrastive_centroid_directions](directions/fit_contrastive_centroid_directions_ZH.md)：从两类文本的指定区域提取分层质心和均值差方向。
- [fit_contrastive_pca_direction](directions/fit_contrastive_pca_direction_ZH.md)：对成对文本的激活进行 PCA，提取对比方向。
- [fit_persona_directions](directions/fit_persona_directions_ZH.md)：比较成对人格回答的区域激活，提取多层人格方向。
- [select_contrastive_direction](directions/select_contrastive_direction_ZH.md)：搜索对比方向及层、位置，按验证效果和 KL 约束选择方向。
- [select_direction_layer](directions/select_direction_layer_ZH.md)：根据人格评估分数与连贯性约束选择一个方向层。

## editing

- [apply_weight_updates](editing/apply_weight_updates_ZH.md)：把权重增量应用到独立模型副本，得到编辑后模型。
- [memit.compute_updates](editing/memit_compute_updates_ZH.md)：为一批事实求解 MEMIT 多层知识编辑权重增量。
- [rome.compute_update](editing/rome_compute_update_ZH.md)：为单条事实求解 ROME 单层 rank-one 权重增量。

## evaluation

- [analyze_binned_outcomes](evaluation/analyze_binned_outcomes_ZH.md)：按显式数值区间汇总样本数量、均值、成功率和标准误。
- [classify_generations](evaluation/classify_generations_ZH.md)：使用固定分类 scorer 对生成文本分类并汇总目标类别比例。
- [compare_direction_geometry](evaluation/compare_direction_geometry_ZH.md)：比较指定层方向的夹角、投影和正交残差。
- [cooccurrence.measure_factual_cooccurrence](evaluation/cooccurrence_measure_factual_cooccurrence_ZH.md)：统计事实主体与客体的语料共现次数，并评估模型事实回答。
- [evaluate_generation_quality](evaluation/evaluate_generation_quality_ZH.md)：用空白分词计算生成文本的 n-gram 熵和词频向量参考相似度。
- [evaluate_generations](evaluation/evaluate_generations_ZH.md)：将生成文本与参考答案比较，计算确定性的答案准确率。
- [grokking.measure_checkpoint_series](evaluation/grokking_measure_checkpoint_series_ZH.md)：测量模加法模型各检查点的性能及 Fourier 学习进度。
- [h_neurons.measure_identification](evaluation/h_neurons_measure_identification_ZH.md)：按固定 H-Neurons 协议识别与编造回答相关的神经元。
- [project_vocabulary](evaluation/project_vocabulary_ZH.md)：把指定层的隐藏表示投影到词表，分析中间层预测。
- [score_activation_outliers](evaluation/score_activation_outliers_ZH.md)：查找超过绝对或相对阈值的大幅值激活。
- [score_activation_replacements](evaluation/score_activation_replacements_ZH.md)：在指定激活替换下计算语言模型损失，可另跑基线进行比较。
- [score_attention_head_perturbations](evaluation/score_attention_head_perturbations_ZH.md)：逐头扰动注意力激活，测量输出分布的变化。
- [score_attention_outliers](evaluation/score_attention_outliers_ZH.md)：对已捕获的注意力概率分析异常受关注的 key 位置。
- [score_centroid_contrast](evaluation/score_centroid_contrast_ZH.md)：比较文本表示到两类质心的相似度并分类。
- [score_continuations](evaluation/score_continuations_ZH.md)：计算候选接续文本的逐条条件分数和成功标记。
- [score_direction_projection](evaluation/score_direction_projection_ZH.md)：测量回答区间均值或整个输入末位置在方向上的投影。
- [score_model](evaluation/score_model_ZH.md)：计算自回归模型的负对数似然和困惑度，并可评估激活干预。
- [score_targets](evaluation/score_targets_ZH.md)：计算 masked language model 对指定目标 token 的概率。
- [score_weight_outliers](evaluation/score_weight_outliers_ZH.md)：按指定统计量查找 MLP 输出投影权重中的异常值。

## generation

- [activation_sharpness_decode](generation/activation_sharpness_decode_ZH.md)：按提示位置的激活熵调整生成或候选答案的解码分数。
- [dola.decode](generation/dola_decode_ZH.md)：通过成熟层与较早层的预测对比进行生成或候选答案评分。
- [generate_text](generation/generate_text_ZH.md)：进行 greedy 或 top-k/nucleus 采样生成，并可按 schedule 应用方向干预。
- [generate_with_bounded_direction](generation/generate_with_bounded_direction_ZH.md)：在限定次数的生成前向中施加方向干预。
- [generate_with_conditional_direction](generation/generate_with_conditional_direction_ZH.md)：在首次 prompt 前向判定条件并锁存结果，触发后施加行为方向。
- [generate_with_unit_intervention](generation/generate_with_unit_intervention_ZH.md)：在生成过程中执行神经元干预计划。
- [generate_with_unit_patch](generation/generate_with_unit_patch_ZH.md)：生成时用引导模型的实时神经元值替换目标模型的选定单元。
- [style_neurons.steer_decode](generation/style_neurons_steer_decode_ZH.md)：置零选定的风格神经元，并以对比解码生成文本。

## intervention

- [ablate_attention_projection_heads](intervention/ablate_attention_projection_heads_ZH.md)：在模型副本中消融指定注意力头的投影权重。
- [define_intervention](intervention/define_intervention_ZH.md)：把单元选择或方向及干预参数组合成可执行干预计划。
- [direction_project_out](intervention/direction_project_out_ZH.md)：构造从 residual 激活中去除指定方向分量的干预计划。
- [orthogonalize_residual_writers](intervention/orthogonalize_residual_writers_ZH.md)：在模型副本中去除 residual 写入权重沿指定方向的分量。

## observation

- [capture_activations](observation/capture_activations_ZH.md)：采集指定组件、层和 token 位置的模型激活。
- [capture_attention_maps](observation/capture_attention_maps_ZH.md)：采集指定层的注意力 logits 或概率。
- [compute_activation_frequency](observation/compute_activation_frequency_ZH.md)：按数据分组统计神经元超过激活阈值的频率。
- [compute_activation_second_moment](observation/compute_activation_second_moment_ZH.md)：计算 MLP key 激活的未中心化二阶矩，供知识编辑使用。

## probing

- [compute_v_information](probing/compute_v_information_ZH.md)：比较条件探针和 zero-input 对照的测试预测，计算 V-information。
- [select_probe_ranked_candidates](probing/select_probe_ranked_candidates_ZH.md)：根据探针对正类的预测概率，为每组选择候选答案。
- [select_sparse_probe_units](probing/select_sparse_probe_units_ZH.md)：训练 L1 稀疏分类探针，并按系数筛选神经元。
- [train_probe](probing/train_probe_ZH.md)：在激活上训练分类探针，并可训练 zero-input 对照。

## selection

- [knowledge_neurons.refine](selection/knowledge_neurons_refine_ZH.md)：聚合同一事实的多条提示，筛选事实和关系共享的知识神经元。
- [select_activation_change_units](selection/select_activation_change_units_ZH.md)：比较兼容模型的激活差异，筛选变化最大的神经元。
- [select_lape](selection/select_lape_ZH.md)：根据分组激活概率的熵筛选组特异神经元。
- [select_safety_heads_sahara](selection/select_safety_heads_sahara_ZH.md)：按累积子空间变化目标贪心选择安全相关注意力头。
- [select_unit_score_contrast](selection/select_unit_score_contrast_ZH.md)：比较两组单元分数，筛选对比神经元集合。
- [select_units](selection/select_units_ZH.md)：按阈值或 top-k 从单元分数中筛选神经元。
- [style_neurons.select_source_only](selection/style_neurons_select_source_only_ZH.md)：根据两组激活频率筛选只属于源风格的神经元。

## training

- [finetune_with_direction_intervention](training/finetune_with_direction_intervention_ZH.md)：在训练前向中施加方向干预，同时微调 LoRA 适配器。
- [reft.train_intervention](training/reft_train_intervention_ZH.md)：训练 LoReFT 表示干预，并构建可供后续步骤使用的模型。
