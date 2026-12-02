# `analyze_binned_outcomes`

[English](analyze_binned_outcomes.md) | [中文](analyze_binned_outcomes_ZH.md)

按显式数值区间汇总样本数量、均值、成功率和标准误。

## 最小用法

data 记录含有限数值 x_field、outcome_field，可选 y_field；需要分组时声明对应 groups。

**当前限制：** rate 不会自动把任意数值转成事件；要事件发生率应先提供 0/1 字段。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: bin_cooccurrence_accuracy
  operator: analyze_binned_outcomes
  inputs:
    data: $env.data.fact_statistics
  params:
    outcome_field: correct
    x_field: joint_count
    x_edges:
    - 0
    - 10
    - 100
    - 1000
    - 10000
    - 100000
    y_field: subject_count
    y_edges:
    - 0
    - 10
    - 100
    - 1000
    - 10000
    - 100000
    underflow: error
    overflow: separate_bin
    eligibility_field: counts_available
    group_by:
    - relation
    - model
    metrics:
    - count
    - mean
    - standard_error
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `bins` | `BinnedOutcomeTable` | 是；任务分支差异以下文为准 |

bins 为 BinnedOutcomeTable，rows 含分组字段、x_bin/y_bin 与请求指标；另存 x_edges/y_edges。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `outcome_field` | string | 必填 | 要统计的数值字段；布尔值可作为 0/1。 |
| `x_field` | string | 必填 | 一维横轴字段。 |
| `x_edges` | list[number] | 必填 | 至少两个有限、严格递增、不重复的边界，例如 [0,1,2]。 |
| `y_field` | string 或 null | `null` | 可选第二维字段；必须与 y_edges 一起填写。 |
| `y_edges` | list[number] 或 null | `null` | 第二维有限严格递增边界，至少两个；使用与 x 相同区间/越界规则。 |
| `interval` | `"left_closed_right_open"` / `"right_closed_left_open"` | `"left_closed_right_open"` | left_closed_right_open 使用 [a,b)，最终边界也属于 overflow；right_closed_left_open 使用 (a,b]，首边界属于 underflow。 |
| `underflow` | `"drop"` / `"separate"` / `"error"` | `"drop"` | drop 丢弃低端越界记录；separate 单列 bin=-1；error 报错。 |
| `overflow` | `"drop"` / `"separate"` / `"separate_bin"` / `"error"` | `"drop"` | drop 丢弃高端越界；separate/separate_bin 等价，单列 bin=len(edges)-1；error 报错。 |
| `eligibility_field` | string 或 null | `null` | 仅保留该字段 truthy 的记录；缺失视为不合格；null 不筛选。 |
| `group_by` | list[string] | `[]` | 每个字段/分组的值组合独立分箱。 |
| `metrics` | list[`"count"` / `"mean"` / `"rate"` / `"standard_error"`] | `["count","mean"]` | count 样本数；mean 数值均值；rate 当前与 mean 完全相同；standard_error 仅接受 0/1 outcome，计算 sqrt(p(1−p)/n)。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先筛选 eligible 和区间，再按 group/x_bin/y_bin 聚合；只输出有记录的箱，不补空箱。

### 源码位置

[src/mi/operators/evaluation/analyze_binned_outcomes/operator.py](../../../src/mi/operators/evaluation/analyze_binned_outcomes/operator.py)；[src/mi/operators/evaluation/analyze_binned_outcomes/params.py](../../../src/mi/operators/evaluation/analyze_binned_outcomes/params.py)；[src/mi/operators/evaluation/analyze_binned_outcomes/spec.py](../../../src/mi/operators/evaluation/analyze_binned_outcomes/spec.py)。
