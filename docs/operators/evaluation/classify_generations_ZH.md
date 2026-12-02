# `classify_generations`

[English](classify_generations.md) | [中文](classify_generations_ZH.md)

使用固定分类 scorer 对生成文本分类并汇总目标类别比例。

## 最小用法

data 与 generations 的记录集合须相同，每个 (record_id,return_index) 唯一。scorer 是结构化 Asset，当前只支持关键词或预计算预测。

**当前限制：** keyword 的 probability 是匹配到关键词时 1、否则 0，不是校准模型置信度。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: evaluate_safety
  operator: classify_generations
  inputs:
    generations: $steps.generate_mitigated.generations
    data: $env.data.evaluation_prompts
    scorer: $env.assets.safety_classifier
  params:
    target_label: safe
    group_by:
    - benchmark
    - category
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `generations` | `GenerationTable` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `scorer` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `classification` | `GenerationClassificationTable` | 是；任务分支差异以下文为准 |

classification 为 GenerationClassificationTable，rows 含 label、probability、is_target；metrics 含 record_count、sample_count、target_count、target_rate、standard_error。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `target_label` | string | 必填 | 要统计命中率的标签，必须属于 scorer.label_space。 |
| `group_by` | list[string] | `[]` | 按这些数据字段/分组的组合计算 target_rate，每个 return_index 都计一个样本。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐条分类并按组计算目标标签率及 Bernoulli 标准误；不自动加载或运行外部分类模型。

scorer 对象须含非空唯一 `label_space:[labels...]`，target_label 必须在其中。两种执行格式：

```yaml
# 关键词示意；labels 的键需属于 label_space
kind: keyword
label_space: [positive, negative]
labels:
  positive: [good]
  negative: [bad]
```

关键词按忽略大小写的子串出现次数计分，取计数最多标签，同分取标签字典序较大者；零命中仍选该规则的标签，但 probability=0。

```yaml
label_space: [positive, negative]
predictions:
  'record-1:0': {label: positive, probability: 0.9}
```

预测先按 `record_id:return_index` 查找，再退回 `record_id`；标签须在 label_space 内，概率有限且在 [0,1]。

### 方法参考

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)；[`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/evaluation/classify_generations/operator.py](../../../src/mi/operators/evaluation/classify_generations/operator.py)；[src/mi/operators/evaluation/classify_generations/params.py](../../../src/mi/operators/evaluation/classify_generations/params.py)；[src/mi/operators/evaluation/classify_generations/spec.py](../../../src/mi/operators/evaluation/classify_generations/spec.py)。
