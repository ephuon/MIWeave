# 实验配置

[English](README.md) | [中文](README_ZH.md)

39 份 YAML 按 30 个方法目录组织。先选择方法，再确认数据准备范围、模型条件和
输出解释。配方中的占位值必须替换；格式示例仅用于理解输入，不是正式实验数据。

## 资源与校验约定

1. 从仓库根目录运行 README 中的命令。命令参数相对于当前工作目录，YAML 本地
   路径相对于 YAML 文件；移动配置时需要主动更新相对路径。
2. 按对应方法的字段类型和记录示例准备 JSON/JSONL；`fields` 是“算子字段 → 原始列名”，
   `groups` 的右侧也读取原始列名。空映射 `{}` 不是资产内容格式。
3. 替换模型来源、固定 revision、数据/资产路径及实际文件 checksum。参考仓库 commit
   用于标识方法版本，不保证该仓库提供配方所命名的数据文件。历史合成材料不能替代论文数据。
4. 先执行 `mi validate CONFIG.yaml --phase static` 检查结构，再执行
   `mi validate CONFIG.yaml --phase output` 检查实际资源和模型条件，最后 `mi run CONFIG.yaml`。
   `mi inspect CONFIG.yaml --resolved` 展示解析后的路径，但不检查文件是否存在。
   使用 `mi validate CONFIG.yaml --phase resolve` 检查资源是否存在，或使用 `--phase output` 执行更完整的预检。
   静态校验通过不代表配方已能运行。
5. 按方法页和算子页的实际输出格式读取结果。小规模运行不代表论文结论已经验证；
   canonical 与 repository_variant 是独立协议，一种通过不能代表另一种通过。

ID 使用唯一字符串或整数；训练标签、分组类别、token 区间和候选答案按消费算子要求准备。
下面各方法页的“数据字段与格式示例”给出当前配置的原始列名及类型；区间使用模型 tokenizer
对应的 token 坐标，不能复制示例数字用于真实文本。文本先按协议渲染 chat/prompt 模板，
再用运行时相同版本的 tokenizer 计算区间。字段转换通用示例见[资源准备](../docs/resources_ZH.md)。
输出读取见[结果与缓存](../docs/execution_ZH.md#结果与缓存)，多卡见[设备说明](../docs/devices_ZH.md#单机多卡)。

## 准备工具与范围

各实验专用的数据准备程序与配置一起放在方法目录中，统一名为 `prepare_data.py`。
从仓库根目录使用 `python -m reproduce.<method>.prepare_data --help` 查看参数；
当前提供 CAST、H-Neurons、Impact of Co-occurrence、Knowledge Circuits、sNeuron-TST
和 Language-Specific Neurons 六个准备入口，具体说明见对应 README 的“数据准备”。
通用下载工具保留在 [`scripts/resources/`](../scripts/README_ZH.md)。

准备命令的本地相对路径以运行命令时所在的目录为基准，因此先切换到仓库根目录，
再按上述 `python -m ...` 方式运行；不要切换到方法子目录后直接运行 `prepare_data.py`。
YAML 中的本地相对路径仍以 YAML 所在目录为基准，两者不要直接照抄。
例如 H-Neurons 准备命令使用 `--records reproduce/data/h-neurons-records.jsonl`，
而 `reproduce/h_neurons/h_neurons_repository_variant.yaml` 对同一文件填写
`source: ../data/h-neurons-records.jsonl`。也可以在命令和 YAML 中填写同一个绝对路径。
路径含空格时，命令中的路径参数需加引号。

## 方法入口

“手工准备”表示本仓库没有该方法的专用准备程序；仍可按其 README 和算子接口准备资源。
六个现有程序的输入前提及覆盖范围如下，均不自动运行论文实验：

| 方法 | 数据准备范围 |
|---|---|
| [acdc](acdc/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [activation_additions](activation_additions/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [activation_decoding](activation_decoding/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [bias_neurons](bias_neurons/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [caa](caa/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [concept_depth](concept_depth/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [conditional_activation_steering](conditional_activation_steering/README_ZH.md) | 有脚本：固定上游来源的小规模 repository_variant，需本地上游仓库 |
| [context_knowledge_probing](context_knowledge_probing/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [dola](dola/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [edge_attribution_patching](edge_attribution_patching/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [false_refusal_mitigation](false_refusal_mitigation/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [grokking_progress_measures](grokking_progress_measures/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [h_neurons](h_neurons/README_ZH.md) | 有脚本：repository_variant 的 16 条训练和 4 条测试记录，需上游文件及本地 tokenizer |
| [harmfulness_refusal_separation](harmfulness_refusal_separation/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [impact_of_cooccurrence](impact_of_cooccurrence/README_ZH.md) | 有脚本：repository_variant 的固定事实与语料子集；canonical 统计表另行准备 |
| [knowledge_circuits](knowledge_circuits/README_ZH.md) | 有脚本：给已有 prompt-only 成对数据追加单 token 答案并生成新区间，不下载论文数据 |
| [knowledge_neurons](knowledge_neurons/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [language_specific_neurons](language_specific_neurons/README_ZH.md) | 有脚本：整理已有语言文本并编码，具体输入条件见方法页 |
| [llm_latent_language](llm_latent_language/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [llmsknow](llmsknow/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [massive_activations](massive_activations/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [memit](memit/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [persona_vectors](persona_vectors/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [pyreft_loreft](pyreft_loreft/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [refusal_direction](refusal_direction/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [rome](rome/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [safety_head_attribution](safety_head_attribution/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [safety_neuron](safety_neuron/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
| [sneuron_tst](sneuron_tst/README_ZH.md) | 有脚本：转换已有 id/text/style JSONL，按方法规则编码为 1024 位置 |
| [systematic_outliers](systematic_outliers/README_ZH.md) | 手工准备，字段和资源要求见方法页 |
