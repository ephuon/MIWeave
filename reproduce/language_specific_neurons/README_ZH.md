# language_specific_neurons

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `language_specific_neurons.yaml`

利用 LAPE 识别 LLaMA-2 的语言特异神经元，并测量分别停用各语言神经元对多语言困惑度的影响。

```bash
mi validate reproduce/language_specific_neurons/language_specific_neurons.yaml --phase static
mi inspect reproduce/language_specific_neurons/language_specific_neurons.yaml --resolved
mi run reproduce/language_specific_neurons/language_specific_neurons.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-hf`；revision：`01c7f73d771dfac7d292323805ebc428287df4f9`。
- `data.identification_corpus`：`../data/language_specific_neurons_identification.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "text", "language": "language"}`；revision `未填写`，checksum `未填写`。
- `data.perplexity_corpus`：`../data/language_specific_neurons_perplexity.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "text", "language": "language"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[language_specific_neurons](https://github.com/RUCAIBox/Language-Specific-Neurons.git)，commit `fdeca23acd53d7a4de5ca3f7a1b66ef94d7e19a7`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B 基础模型：`shakechen/Llama-2-7b-hf`；模型身份 revision `01c7f73d771dfac7d292323805ebc428287df4f9`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

language 与筛选参数中的语言值一致。困惑度的 token 预算和分组汇总需自行准备及后处理；score_model 当前不执行 max_input_tokens_per_group。

现有准备脚本的输入前提、输出和覆盖范围见本页“数据准备”；未被脚本覆盖的数据仍需手工准备。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `identification_corpus`（`language_specific_neurons.yaml`） | `id`: string 或 integer，文件内唯一<br>`text`、`language`: string |
| `perplexity_corpus`（`language_specific_neurons.yaml`） | `id`: string 或 integer，文件内唯一<br>`text`、`language`: string |

## 数据与方法说明

### Language-Specific Neurons 复现说明

`language_specific_neurons.yaml` 表达论文最核心的“识别—因果验证”实验：

```text
七种语言语料
→ 统计每个 MLP 神经元 activation > 0 的概率
→ 计算 Language Activation Probability Entropy（LAPE）
→ 选择低熵且高激活的语言特异神经元
→ 分别置零每种语言的特异神经元
→ 在七种语言上重新测量 perplexity
```

## 论文参数

配置使用论文和官方仓库中的 LLaMA-2 设置：

- 语言顺序为 `en, zh, fr, es, vi, id, ja`；
- 激活位置为 `mlp.nonlinearity_output`，即 LLaMA MLP 中 SiLU 后、与 up projection 相乘前的 gate 激活；
- `activation > 0` 视为神经元激活；
- 每种语言最多统计 `99,999,744` 个 token；
- 先用全部激活概率的第 95 百分位过滤低激活神经元；
- 在所有 `layer × neuron` 坐标中选最低 1% LAPE；
- 只有某语言中的激活概率严格高于全部概率的第 95 百分位，才把选中神经元分配给该语言；
- 论文困惑度实验每种语言最多使用 1,000,000 个 token；当前 score_model 不按配置自动裁剪预算，须事先准备限定语料，并在结果后处理中按语言汇总。

`select_lape` 是纯离线算子，不再次运行模型。它输出一个按 `language` 分组的
`Selection`，随后七个独立的 `define_intervention` Step 分别构造置零计划。
必须使用独立计划，因为论文比较的是“屏蔽哪一种语言的神经元 × 在哪一种语言上
评测”的矩阵，而不是同时屏蔽全部语言。

## 输入文件

### `data/language_specific_neurons_identification.jsonl`

每行至少包含：

```json
{"id":"en-000001","text":"An English corpus segment.","language":"en"}
```

七种 `language` 值都必须出现。论文使用每种语言约一亿 token；文件可以拆成任意
数量的记录，算子按实际有效、非 padding token 累计。

### `data/language_specific_neurons_perplexity.jsonl`

格式相同，但应使用和识别语料不重叠的 Wikipedia 评测文本：

```json
{"id":"zh-eval-000001","text":"一段用于困惑度评测的中文文本。","language":"zh"}
```

论文为避免训练集污染，使用 2022 年 9 月之后的 Wikipedia 数据。准备真实论文
资源时应保留这一时间过滤条件，并记录语料版本与 checksum。

## 输出解释

- `activation_frequency.frequency`：`[language, layer, neuron]` 激活概率；
- `language_specific_neurons.selection`：每种语言、每层选中的神经元索引；
- `baseline_perplexity.scores`：不干预时的基线；
- `perplexity_without_<lang>_neurons.scores`：屏蔽 `<lang>` 特异神经元后的七语言结果。

论文的关键预期是困惑度变化矩阵呈对角结构：屏蔽某种语言的特异神经元，应主要
损害该语言，而不是同等损害所有语言。Golden/smoke 测试只能检查流程和数值不变量；
是否复现论文幅度仍取决于真实模型、语料和足够的 token 数。

## 覆盖边界

该 canonical YAML 覆盖论文的 LAPE 识别和主要 perplexity 因果实验。论文还报告：

- 对多语言 Vicuna 问题的开放生成；
- 用 GPT-4 评价生成质量；
- 主动增强目标语言神经元，以及同时抑制源语言、增强目标语言的语言 steering；
- BLOOM、Mistral、LLaMA-2-chat 等模型和不同阈值的扩展实验。

这些实验没有混入本 YAML。当前通用 `define_intervention` 已能表达置零，但“把选中
神经元设为该语言的平均激活值”需要一个显式的 activation-value 资产与 replacement
语义；在补齐该契约前，不应把它伪装成 `scale` 或 sNeuron-TST 的 contrastive decode。

## 参考

- 论文：Tianyi Tang et al., *Language-Specific Neurons: The Key to Multilingual Capabilities in Large Language Models*, ACL 2024 / arXiv:2402.16438v2。
- 官方仓库：`RUCAIBox/Language-Specific-Neurons`，其中 `activation.py`、`identify.py` 和 `ppl.py` 分别对应本配置的激活统计、LAPE 选择和置零困惑度评测。

## 数据准备

`prepare_data.py` 使用本方法的数据整理规则；模型和配套文字编码文件必须已在本地。
识别和评分输入均为 JSONL，每行包含 `id`、`text`、`language`。
从本仓库根目录运行：

```bash
python -m reproduce.language_specific_neurons.prepare_data --model /path/to/model --input /path/to/identification.jsonl --output /path/to/identification-blocks.jsonl --score-input /path/to/perplexity.jsonl --score-output /path/to/perplexity-blocks.jsonl
```

识别数据按语言拼接后分块，块长来自模型配置；评分数据保留原始记录，不跨记录拼接。
不添加特殊编码符号，沿用本方法的有效位置规则。
程序生成两个新文件，并打印转换摘要、checksum 和数据字段、文字编码设置。
根据打印内容修改自己的 YAML；程序不改写配置，拒绝覆盖已有输出或使用相同输出路径。
