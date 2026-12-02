# `score_targets`

[English](score_targets.md) | [中文](score_targets_ZH.md)

计算 masked language model 对指定目标 token 的概率。

## 最小用法

data 每条 input 恰有一个模型 mask，target 必须编码为单 token。可选 planlist 必须是结构化 InterventionPlanList。

**当前限制：** 不能用 score_model 的自回归 NLL 代替这里的 mask 目标概率。这里确实按记录选组，与通用生成/评分的共享计划消费逻辑不同。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/knowledge_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: baseline
  operator: score_targets
  inputs:
    data: $env.data.prompts
  params:
    metrics:
    - probability
    - log_probability
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `planlist` | `InterventionPlanList` | 否 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `scores` | `ScoreTable` | 是；任务分支差异以下文为准 |

scores 为 ScoreTable，rows 含目标 ID、请求概率、group_values、intervention_group_value、intervention_applied；另有 planlist_fingerprint 和分组维度。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `target_field` | string | `"target"` | 当前 _masked_record 固定读取映射后的 target 字段，执行不读取此参数；自定义原始字段请通过数据 fields.target 映射。 |
| `group_by` | string 或 null | `null` | 当前未读取；不输出按此字段聚合的指标。 |
| `metrics` | list[`"probability"` / `"log_probability"`] | `["probability"]` | probability：目标 softmax 概率；log_probability：自然对数概率；非空唯一，可同时请求。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

在唯一 mask 位置评分；可选 unit plan 仅接受 tokens:prediction，支持 zero/scale。此算子有独立分组消费逻辑：按记录 group_dimension 恰好匹配一个计划；无分组时必须恰好一个计划。

### 源码位置

[src/mi/operators/evaluation/score_targets/operator.py](../../../src/mi/operators/evaluation/score_targets/operator.py)；[src/mi/operators/evaluation/score_targets/params.py](../../../src/mi/operators/evaluation/score_targets/params.py)；[src/mi/operators/evaluation/score_targets/spec.py](../../../src/mi/operators/evaluation/score_targets/spec.py)。
