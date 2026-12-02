# acdc

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `acdc_ioi.yaml`

使用损坏激活值的 ACDC 发现 IOI 电路。

```bash
mi validate reproduce/acdc/acdc_ioi.yaml --phase static
mi inspect reproduce/acdc/acdc_ioi.yaml --resolved
mi run reproduce/acdc/acdc_ioi.yaml
```

### 输入与版本

- 模型：`gpt2-small`；revision：`607a30d783dfa663caf39e06633721c8d4cfcd7e`。
- `data.ioi_pairs`：`../data/ioi_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "clean": "clean_prompt", "corrupted": "corrupted_prompt"}`；revision `未填写`，checksum `sha256:<replace-with-ioi-pairs-sha256>`。

### 资源来源

- 方法与数据准备参考：[acdc](https://github.com/ArthurConmy/Automatic-Circuit-Discovery.git)，commit `bc99ace817974b5584b7ee203d596a8e2bbcd399`。
- 通过 TransformerLens 加载的 OpenAI GPT-2 Small 模型快照：`openai-community/gpt2`；固定 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

clean/corrupted 按同一模板生成，并保持图算子要求的位置与长度兼容。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `ioi_pairs`（`acdc_ioi.yaml`） | `id`: string 或 integer，文件内唯一<br>`clean_prompt`、`corrupted_prompt`: string |

## 数据与方法说明

### ACDC 复现实验配置

`acdc_ioi.yaml` 表达论文 IOI Figure 1 的单次 ACDC 搜索：GPT-2 Small、逐记录 clean/ABC-corrupted 输入、最后 token 的 KL objective、corrupted activation patch、`0.0575` 阈值、默认降序 head 遍历，以及论文作图前使用的输入—输出路径清理。

仓库提供 ACDC 执行实现；此配方不附带正式模型和数据，准备完成后按所列参数执行单次搜索。

## 1. 业务数据流

```text
ioi_pairs
├── clean member ───────┐
└── corrupted member ──┴── acdc.discover_circuit
                              ├── CircuitGraph
                              └── EdgeDecisionTable
```

候选图构造、activation cache、逐边 patch、评分和剪枝都在同一个 Step 内完成。输出只保留标准化电路和可审计的逐边判定。

## 2. 输入文件

### `data/ioi_pairs.jsonl`

每行必须包含一个逐项对应的 clean/corrupted prompt：

```json
{"id":"ioi-0001","clean_prompt":"When Alice and Bob went to the store, Bob gave a book to","corrupted_prompt":"When Alice and Bob went to the store, Charlie gave a book to"}
```

要求：

- `id` 在数据集中唯一；
- clean 与 corrupted prompt 使用同一 tokenizer 后长度相同；
- 两个 prompt 的目标预测位置都是最后一个有效 token；
- 数据在进入本 YAML 前已经固定顺序和具体文本，不由算子在线随机生成。

论文 Figure 1 使用 50 条单模板 IOI clean 数据及 ABC corrupted 数据。若使用不同模板、样本数或 corrupted 分布，仍能运行同一算子，但不应宣称精确复现该图。

## 4. 结果解释

`CircuitGraph` 包含完整候选节点/边字典，以及阈值搜索和 `input_output_paths` 后处理后最终保留的边。`EdgeDecisionTable` 自带同一图粒度和节点字典，并按实际测试顺序保存：

- 测试前当前子图的 KL；
- 临时移除候选边后的 KL；
- 两者差值；
- `prune` 或 `keep`；
- 判定后的搜索阶段剩余边数；
- 固定仓库断连节点的自动 incoming-edge 移除（不伪造成判定 row）；
- 搜索结束边数、路径清理移除的边和最终边数。

两个输出携带一致的 model、data、objective、graph 和 discovery fingerprint。ACDC 对数据分布、metric、图粒度、遍历顺序和阈值敏感；比较两次结果时应核对这些 fingerprint、YAML 和算子版本，不能只比较最终边数。

## 5. 覆盖边界

该 YAML 不执行：

- 多阈值 sweep 或 ROC/AUC；
- 与人工 IOI circuit 的 TPR/FPR 比较；
- 置零消融；
- combined attention-input 图；
- neuron/residual-dimension 或逐 token-position 图；
- 每轮图片、Plotly、pickle 或 W&B 输出；
- SP、HISP 或其他电路发现基线。

这些能力不是单次 ACDC 核心搜索的必需部分。需要时应使用多个 Core IR 实验和后续通用评测/渲染步骤组合。
