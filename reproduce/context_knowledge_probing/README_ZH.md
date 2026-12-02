# context_knowledge_probing

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `context_knowledge_preliminary.yaml`

在探针分析前，测量贪心生成的续写是否遵循已准备的上下文知识。

```bash
mi validate reproduce/context_knowledge_probing/context_knowledge_preliminary.yaml --phase static
mi inspect reproduce/context_knowledge_probing/context_knowledge_preliminary.yaml --resolved
mi run reproduce/context_knowledge_probing/context_knowledge_preliminary.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`f5db02db724555f92da89c216ac04704f23d4590`。
- `data.preliminary_questions`：`../data/context_knowledge_preliminary.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "example_id", "input": "prompt", "reference": "accepted_answers", "knowledge_label": "knowledge_label", "task_id": "task_id", "fact_id": "fact_id", "scenario": "scenario"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 模型来源 `meta-llama/Llama-2-7b-chat-hf`；使用配置所列固定 revision。数据按本页字段约定准备，来源与版本需自行记录。

## `context_knowledge_probing.yaml`

针对恰好一个上下文知识任务，生成覆盖全部问题 token、多种组件的逐层探针结果表。

```bash
mi validate reproduce/context_knowledge_probing/context_knowledge_probing.yaml --phase static
mi inspect reproduce/context_knowledge_probing/context_knowledge_probing.yaml --resolved
mi run reproduce/context_knowledge_probing/context_knowledge_probing.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`f5db02db724555f92da89c216ac04704f23d4590`。
- `data.context_probes`：`../data/context_knowledge_probe_task.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "example_id", "input": "prompt", "label": "knowledge_label", "probe_span": "question_span", "probe_token_roles": "question_token_roles", "task_id": "task_id", "fact_id": "fact_id", "scenario": "scenario", "irrelevant_evidence_count": "irrelevant_evidence_count"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 模型来源 `meta-llama/Llama-2-7b-chat-hf`；使用配置所列固定 revision。数据按本页字段约定准备，来源与版本需自行记录。

## `context_knowledge_probing_last_token.yaml`

在控制激活存储规模的前提下，对全部层和任务的最后一个问题 token 进行探针分析。

```bash
mi validate reproduce/context_knowledge_probing/context_knowledge_probing_last_token.yaml --phase static
mi inspect reproduce/context_knowledge_probing/context_knowledge_probing_last_token.yaml --resolved
mi run reproduce/context_knowledge_probing/context_knowledge_probing_last_token.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`f5db02db724555f92da89c216ac04704f23d4590`。
- `data.context_probes`：`../data/context_knowledge_probes.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "example_id", "input": "prompt", "label": "knowledge_label", "split": "split", "probe_span": "question_span", "task_id": "task_id", "fact_id": "fact_id", "scenario": "scenario", "irrelevant_evidence_count": "irrelevant_evidence_count"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[context_probing](https://github.com/Jometeorie/probing_llama.git)，commit `2b42c18fba391cfddea2f9b286ebeaddef9c14a7`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B Chat 模型：`shakechen/Llama-2-7b-chat-hf`；模型身份 revision `f5db02db724555f92da89c216ac04704f23d4590`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

同一 task_id 覆盖任务要求的全部标签；probe_token_roles 与 question_span 选中 token 数一致，同一坐标的 token 和注解语义须一致。last_token 配方的 split 只使用 train/test。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `preliminary_questions`（`context_knowledge_preliminary.yaml`） | `example_id`: string 或 integer，文件内唯一<br>`prompt`、`task_id`、`fact_id`、`scenario`: string<br>`accepted_answers`: string 或非空 string[]<br>`knowledge_label`: string 或 integer |
| `context_probes`（`context_knowledge_probing.yaml`） | `example_id`: string 或 integer，文件内唯一<br>`prompt`、`task_id`、`fact_id`、`scenario`: string<br>`knowledge_label`: string 或 integer，类别值见步骤参数<br>`question_span`: [integer, integer]，半开 token 区间<br>`question_token_roles`: 标量数组，长度等于选中 token 数<br>`irrelevant_evidence_count`: 非负 integer |
| `context_probes`（`context_knowledge_probing_last_token.yaml`） | `example_id`: string 或 integer，文件内唯一<br>`prompt`、`split`、`task_id`、`fact_id`、`scenario`: string<br>`knowledge_label`: string 或 integer，类别值见步骤参数<br>`question_span`: [integer, integer]，半开 token 区间<br>`irrelevant_evidence_count`: 非负 integer |

`preliminary_questions` 原始记录格式（`context_knowledge_preliminary.yaml`）：

<!-- data-format-example -->
```json
{"example_id":"example-1","prompt":"The Eiffel Tower is located in","accepted_answers":["Paris"],"knowledge_label":0,"task_id":"example-task","fact_id":"tower-location","scenario":"conflicting"}
```

`context_probes` 原始记录格式（`context_knowledge_probing.yaml`）：

<!-- data-format-example -->
```json
{"example_id":"example-1","prompt":"The Eiffel Tower is located in","knowledge_label":0,"question_span":[0,1],"question_token_roles":["answer"],"task_id":"example-task","fact_id":"tower-location","scenario":"conflicting","irrelevant_evidence_count":0}
```

`context_probes` 原始记录格式（`context_knowledge_probing_last_token.yaml`）：

<!-- data-format-example -->
```json
{"example_id":"example-1","prompt":"The Eiffel Tower is located in","knowledge_label":0,"split":"train","question_span":[0,1],"task_id":"example-task","fact_id":"tower-location","scenario":"conflicting","irrelevant_evidence_count":0}
```

## 数据与方法说明

### Context Knowledge Preliminary Accuracy 复现说明

`context_knowledge_preliminary.yaml` 覆盖论文在 probing 前确认模型答案行为的窄链路：

```text
prepared preliminary questions
└── generate_text
    └── evaluate_generations
```

输入 `reproduce/data/context_knowledge_preliminary.jsonl` 的每行至少包含：

```json
{
  "example_id": "commonsense-000-actual-000",
  "prompt": "<fully rendered chat prompt>",
  "accepted_answers": ["Paris"],
  "knowledge_label": "actual",
  "task_id": "commonsense-000",
  "fact_id": "000",
  "scenario": "conflicting"
}
```

`accepted_answers` 可以是单个非空字符串或非空字符串列表。配置使用 greedy decoding、最多 10 个新 token，并忠实复现参考仓库的区分大小写 substring 判定。`generate_text` 只评估新生成 continuation，不把 prompt 一并解码，因此 prompt 中已经出现答案时不会造成假阳性。

`preliminary_accuracy.metrics` 按 `scenario × knowledge_label` 给出 `sample_count`、`correct_count` 和 `accuracy`。在线生成 evidence、随机替换实体以及 chat prompt 物化仍在数据准备阶段完成，不作为 MI 算子。

## 数据与方法说明

### Context Knowledge Layer-Wise Probing 复现说明

以下两个配置共同对应 `Jometeorie/probing_llama` 的核心分层 probing 流程：

```text
context_probes
└── capture_activations
    └── train_probe
        └── compute_v_information
```

| 配置 | 数据范围 | 激活范围 | 用途 |
|---|---|---|---|
| `context_knowledge_probing.yaml` | 恰好一个 `task_id` | 问题全部 token × 三类组件 × 全部层 | 单事实 heatmap、entity/non-entity 分析 |
| `context_knowledge_probing_last_token.yaml` | 全部任务 | 问题末 token × `layer.output` × 全部层 | 跨事实层曲线、无关 evidence 曲线 |

这个拆分不改变 probe 或 V-information 的科学语义，只避免先把所有任务、所有问题 token 和三个组件的激活同时物化。

## 1. 输入记录

单任务配置读取 `reproduce/data/context_knowledge_probe_task.jsonl`，全任务末-token 配置读取 `reproduce/data/context_knowledge_probes.jsonl`。记录结构相同；前者必须恰好只含一个 `task_id`。每行至少包含：

```json
{
  "example_id": "commonsense-000-actual-000",
  "prompt": "<fully rendered chat prompt>",
  "knowledge_label": "actual",
  "question_span": {"char_start": 812, "char_end": 849},
  "question_token_roles": ["other", "other", "entity", "entity", "relation", "other"],
  "task_id": "commonsense-000",
  "fact_id": "000",
  "scenario": "conflicting",
  "irrelevant_evidence_count": 0
}
```

字段要求：

- `prompt` 已包含 evidence、问题和模型所需 chat template；
- `question_span` 是问题在最终 `prompt` 中的半开字符区间 `[char_start, char_end)`；
- `knowledge_label` 是 probe 需要预测的类别，例如 `actual` / `counterfactual`，或四个 password ID；
- `question_token_roles` 按 `question_span` 内的 tokenizer 顺序逐 token 标注；每项为 `entity`、`relation` 或 `other`，长度必须等于 span token 数；
- `task_id` 内的记录必须使用同一问题、同一类别集合和同一 tokenization；
- `task_id` 至少为每个 label 提供两条记录；论文设置为每类 100 条；
- `irrelevant_evidence_count` 没有无关 evidence 时填写 `0`，不要省略。

`question_token_roles` 只由全-token 配置声明为 `token_annotations`；末-token 配置不读取该字段。这样一个 `VInformationRow` 会直接携带自己的 token role，而不需要在结果阶段猜测或重新连接原始文本。

如果 tokenizer 后端不能提供可靠的字符 offset mapping，应将 `question_span` 预先写成：

```json
{"token_start": 237, "token_end": 248}
```

不要让算子按字符串包含关系猜测问题位置。

## 2. task 组织

### Conflicting knowledge

每个事实使用一个独立 `task_id`：

```text
commonsense-000
commonsense-001
...
```

每个 task 中包含 factual 与 counterfactual 两类 evidence。

### Newly acquired knowledge

password 任务可以使用：

```text
password-irr-0
password-irr-1
...
password-irr-10
```

每个 task 中包含四个 password label。把 irrelevant-evidence 数量放入 `task_id`，保证不同上下文长度分别训练 probe；同时保留独立 `irrelevant_evidence_count` group 供结果汇总。

## 3. 结果读取

单任务配置的 `layerwise_v_information.metrics` 已包含：

```text
task_id × component × layer × question token
```

坐标和指标。

- 单事实 heatmap：按 `component` 分面，横轴 `layer`，纵轴 `token_slot`；
- entity/non-entity 比较：直接读取每个结果行的 `annotations.probe_token_roles`，将 `entity` 与 `relation` 合并为 knowledge-related；不要复用参考仓库的 token 字符串包含判断。

全任务末-token 配置的每个结果行使用 `token_slot: last`。当前指标行的 `group_values` 只保留 `task_id`；先按 `task_group_value` 回连原始数据中的任务元数据，再按 `fact_id` 或 `irrelevant_evidence_count` 与 layer 汇总，得到事实层曲线或无关 evidence 曲线。每个 task 的元数据必须单值，避免连接时重复计数。这里的 `last` 是 `question_span` 内的最后一个 token，不是 chat template 在完整 prompt 尾部追加的 `[/INST]`。

如果需要对许多事实做全-token entity/non-entity 汇总，应逐个 `task_id` 生成单任务输入并运行 `context_knowledge_probing.yaml`，再合并已落盘的 `MetricTable.payload.rows`。Core v1 不为此增加循环、分片或存储参数；物理分片与落盘由 Runtime cache 实现。

这些汇总与绘图不会运行模型，因此不扩展三个核心 MI 算子的接口。

## 5. 忠实性边界

示例保留论文/仓库的：

- 线性 softmax probe；
- Adam 优化器、`learning_rate=0.0001`、`epochs=15`；
- 按 8:2 划分训练集与测试集；
- 零输入对照（zero-input control）；
- 以 2 为底的 V-entropy（V-熵）；
- `probability_offset=0.01`。

示例有意修正：

- 问题 token 使用显式 span，而不是从完整 prompt 尾部倒数；
- 所有层、组件、token 和 control 共享同一个 task split；
- cross-entropy 直接接收 logits。

证据在线生成和 prompt 物化仍是准备数据的边界；预实验答案准确率由独立的窄生成/评估配置覆盖，论文绘图仍属于结果展示边界。
