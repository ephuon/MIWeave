# knowledge_neurons

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `knowledge_neurons.yaml`

针对含 mask 的事实提示，识别、细化、抑制和增强知识神经元。

```bash
mi validate reproduce/knowledge_neurons/knowledge_neurons.yaml --phase static
mi inspect reproduce/knowledge_neurons/knowledge_neurons.yaml --resolved
mi run reproduce/knowledge_neurons/knowledge_neurons.yaml
```

### 输入与版本

- 模型：`bert-base-cased`；revision：`cd5ef92a9fb2f889e972770a36d4ed042daf221e`。
- `data.pararel_prompts`：`../data/pararel_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "prompt_id", "input": "prompt", "target": "object", "fact_id": "fact_id", "relation": "relation"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[knowledge_neurons](https://github.com/Hunter-DDM/knowledge-neurons.git)，commit `922dfd9e05ef55f46af078ba4bd334989a45a618`。
- Knowledge Neurons 专用的 BERT Base Cased 模型（LayerNorm epsilon 为 1e-5）：`google-bert/bert-base-cased`；固定 revision `cd5ef92a9fb2f889e972770a36d4ed042daf221e`。
- Knowledge Neurons 使用的 BERT Base Cased 模型：`google-bert/bert-base-cased`；固定 revision `cd5ef92a9fb2f889e972770a36d4ed042daf221e`。
- 转换为 Toolkit JSONL 的官方 34 类关系 PARAREL all-bags 数据：`knowledge_neurons`；固定 revision `922dfd9e05ef55f46af078ba4bd334989a45a618`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

同一 fact_id 收集多条提示，保留 relation；每条 prompt 含模型支持的 mask，object 是目标文本。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `pararel_prompts`（`knowledge_neurons.yaml`） | `prompt_id`: string 或 integer，文件内唯一<br>`prompt`、`object`、`fact_id`、`relation`: string |

## 数据与方法说明

### Knowledge Neurons 复现配置

`knowledge_neurons.yaml` 表达 Knowledge Neurons 仓库 1→2→3 的最小核心流程：

```text
masked prompts
→ Integrated Gradients
→ 逐 prompt 粗筛
→ 跨 paraphrase 细化
→ baseline / 抑制 / 增强目标概率
```

## 输入数据

`./reproduce/data/pararel_prompts.jsonl` 使用一条 prompt 一行的扁平结构。同一事实的 paraphrase 共享 `fact_id`：

```json
{"prompt_id":"P36-Q27-template-1","prompt":"The capital of Ireland is [MASK].","object":"Dublin","fact_id":"P36-Q27-Dublin","relation":"P36"}
{"prompt_id":"P36-Q27-template-2","prompt":"Ireland's capital city is [MASK].","object":"Dublin","fact_id":"P36-Q27-Dublin","relation":"P36"}
```

运行前必须保证：

- `prompt_id` 唯一；
- 每条 prompt 恰好包含一个 `bert-base-cased` mask token；
- `object` 在不添加特殊 token 时编码为一个词表 token；
- 同一 `fact_id` 只属于一个 `relation`；
- 每个事实至少准备 3 个不同 prompt；严格复现论文数据时应使用经过论文规则过滤的 PARAREL 集合。

数据 source 可以替换为实际注册的数据 URI，但字段归属不能移入算子参数。

## 固定 revision

配置已经固定 `bert-base-cased` revision。手动准备 PARAREL 数据并核对字段、固定版本与 checksum；参考代码仓库 commit 为 `922dfd9e05ef55f46af078ba4bd334989a45a618`。

## 积分端点规则

论文公式使用 `k = 1 ... m` 的右端点近似，而核对 commit 的 `scaled_input` 使用 `k = 0 ... m - 1` 的左端点近似。本配置设置：

```yaml
integration_rule: riemann_right
```

Canonical YAML 使用 `riemann_right` 严格表达论文公式。若需要复现参考仓库
固定 commit 的左端点实现，应建立独立的 repository-variant 配置并显式改为
`riemann_left`，不得混入论文 canonical 配置。

## 输出连接

三个 `TargetScoreTable` 都保持一条输入记录一行，可按 `record_id` 连接。抑制或增强的相对概率变化为：

```text
(intervened_probability - baseline_probability) / baseline_probability
```

再按 `relation` 对该比率取平均即可得到论文图 4、图 5 使用的关系级统计。该离线汇总和绘图不属于本轮算子。

细化结果会保留全部 `fact_id`。若某个事实没有选中神经元，它以空映射进入 `define_intervention`，后者生成显式 no-op 计划。`score_targets` 要求每个数据分组恰好匹配一个计划；缺失、多余或重复计划会直接失败，不会被当作 baseline。

## 激活对照

论文中的 activation baseline 不需要新算子。复制 attribution、selection 和 refinement 三个 Step，并修改：

```yaml
method: activation
```

以及：

```yaml
threshold_ratio: 0.5
```

即可得到相同类型的 fact-level selection，后续干预和评分链保持不变。

## 覆盖边界

当前配置覆盖：

- mask 位置全部层 FFN post-activation 的 20 点 Integrated Gradients；canonical 使用论文的右端点规则，参考仓库的左端点须使用独立变体；
- 每条 prompt 的 `0.2 * max` 粗筛；
- 事实级 `0.7` 初始 share、`0.05` 调整、目标均值 `[2, 5]`、最多 6 次计算；
- 至少 3 条 prompt 共享与关系级 `0.1` share；
- knowledge neurons 置零和乘 2；
- baseline、抑制和增强后的 gold token probability。

当前不覆盖 BINGREL 抓取与激活分析、触发 prompt 检索、知识更新、关系擦除、自动绘图和多 token target。
