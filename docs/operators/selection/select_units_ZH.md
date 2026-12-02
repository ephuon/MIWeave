# `select_units`

[English](select_units.md) | [中文](select_units_ZH.md)

按阈值或 top-k 从单元分数中筛选神经元。

## 最小用法

scores 为 UnitScores，records 含 record_id、group_values、layers（层号→分数数组）；保留原始记录的分组含义。

**当前限制：** per:global 不会把 records 变成全局 layers。当前此输出直接传 define_intervention 会在计划消费时失败；静态类型校验目前无法发现这一结构差异。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/knowledge_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: select
  operator: select_units
  inputs:
    scores: $steps.attribute.scores
  params:
    threshold_ratio: 0.2
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `scores` | `UnitScores` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `selection` | `Selection` | 是；任务分支差异以下文为准 |

selection 为 Selection，payload.records 每项含 record_id、group_values、layers；另有 component、source_method、group_dimensions。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `threshold` | number 或 null | `null` | 绝对分数下限；与 threshold_ratio、top_k 互斥。 |
| `threshold_ratio` | number；>0.0；≤1.0 或 null | `null` | 保留 score ≥ 比例×该记录跨层最大有符号分数；三种筛选参数全省略时有效为 0.2。 |
| `threshold_mode` | `"absolute"` / `"relative"` 或 null | `null` | absolute/relative 均能通过校验，但当前执行不读取此字段；实际规则由 threshold 或 threshold_ratio 决定。 |
| `top_k` | integer；>0 或 null | `null` | 每条记录跨层取前 k 个，按分数降序，同分层号/神经元升序。 |
| `per` | `"record"` / `"group"` / `"global"` 或 null | `null` | record/group/global 当前均未改变执行；实际始终逐记录筛选，不做组级或全局合并。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

三种筛选方式最多填一种。分数有符号，不自动取绝对值或分层归一化；例如 ratio=0.2 不等于选择 20% 的单元。

### 源码位置

[src/mi/operators/selection/select_units/operator.py](../../../src/mi/operators/selection/select_units/operator.py)；[src/mi/operators/selection/select_units/params.py](../../../src/mi/operators/selection/select_units/params.py)；[src/mi/operators/selection/select_units/spec.py](../../../src/mi/operators/selection/select_units/spec.py)。
