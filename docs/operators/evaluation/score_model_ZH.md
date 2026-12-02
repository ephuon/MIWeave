# `score_model`

[English](score_model.md) | [中文](score_model_ZH.md)

计算自回归模型的负对数似然和困惑度，并可评估激活干预。

## 最小用法

data 每条至少两个有效 token；text 字段存在时优先重新编码 text，否则使用单窗口布局。可选 planlist 使用共享 forward 计划执行。

**当前限制：** 共享执行器同时应用列表内全部 plan，不按 group_value 分次运行。现有非连续 mask 会先压缩为有效 IDs；需要区间评分或物理位置计划时，应使用连续布局以保持坐标一致。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/actadd_transformers.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: baseline_score
  operator: score_model
  inputs:
    data: $env.data.prompts
  params:
    metrics:
    - mean_nll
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
| `token_scores` | `TokenScoreTable` | 否；启用条件见下文 |

scores 为 ScoreTable，rows 含 record_id、mean_nll、perplexity、group_values；token_scores 为 TokenScoreTable，rows 含 record_id、nll，数组第 0 项对应序列第 2 个 token。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `metrics` | list[`"mean_nll"` / `"perplexity"`] | `["mean_nll","perplexity"]` | mean_nll/perplexity 声明列表须非空唯一；当前实现始终同时输出两者，不按列表裁剪。 |
| `group_by` | string 或 null | `null` | 当前未读取；结果按记录输出，不进行分组汇总。 |
| `return_token_scores` | boolean | `false` | true 额外输出 token_scores，保存所有接续位置 NLL 数组；false 省略该端口。 |
| `exclude_intervention_positions` | boolean | `false` | 当前未读取；true 也不会排除干预位置。 |
| `max_input_tokens_per_group` | integer；>0 或 null | `null` | 当前未读取；不做 token 预算截断。 |
| `score_span_field` | string 或 null | `null` | 可选命名 token 区间；仅对其中 index>0 的目标 token 平均 NLL。需布局且恰好一个非空有效区间；text 重编码路径不能用。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

teacher-force 用位置 t−1 logits 预测 t，mean_nll 平均有效序列中除首 token 外的损失，perplexity=exp(mean_nll)。score_span_field 只改变记录均值，token_scores 仍保存完整数组。

### 源码位置

[src/mi/operators/evaluation/score_model/operator.py](../../../src/mi/operators/evaluation/score_model/operator.py)；[src/mi/operators/evaluation/score_model/params.py](../../../src/mi/operators/evaluation/score_model/params.py)；[src/mi/operators/evaluation/score_model/spec.py](../../../src/mi/operators/evaluation/score_model/spec.py)。
