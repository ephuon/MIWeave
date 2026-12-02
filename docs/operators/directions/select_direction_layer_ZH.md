# `select_direction_layer`

[English](select_direction_layer.md) | [中文](select_direction_layer_ZH.md)

根据人格评估分数与连贯性约束选择一个方向层。

## 最小用法

directions 提供 directions 数组，各项含 layer；evaluations 提供每层、指定 strength 恰好一行评估，含 coherence_mean、正 sample_count 及 objective 指定字段。

**当前限制：** 必须先准备 layer/strength/coherence 评估表；classify_generations 的一般分类结果不自动变成此格式。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/persona_vectors/persona_vectors.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: choose_evil_layer
  operator: select_direction_layer
  inputs:
    directions: $steps.fit_evil_directions.directions
    evaluations: $env.assets.layer_evaluations
  params:
    strength: 2.0
    objective: maximize_trait_mean
    minimum_coherence: 50.0
    tie_break: lower_layer
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `directions` | `ResidualDirectionSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `evaluations` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `direction` | `ResidualDirection` | 是；任务分支差异以下文为准 |
| `report` | `DirectionSelectionReport` | 是；任务分支差异以下文为准 |

direction 为选中的 ResidualDirection；report.payload.rows 含 layer、score、coherence、eligible、selected。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `strength` | number | 必填 | 按数值相等筛选评估行对应的干预强度，不在此步骤执行干预。 |
| `objective` | string | 必填 | 评估行中希望最大化的数值字段名；该字段缺失时当前代码退回 score。 |
| `minimum_coherence` | number | 必填 | 仅保留 coherence_mean 大于等于此值的层。 |
| `tie_break` | `"lower_layer"` / `"higher_layer"` | 必填 | lower_layer 同分取较小层号；higher_layer 同分取较大层号。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先检查每层评估行唯一、分数有限，再施加 coherence 门槛，按最大目标分数与 tie_break 选择。

### 源码位置

[src/mi/operators/directions/select_direction_layer/operator.py](../../../src/mi/operators/directions/select_direction_layer/operator.py)；[src/mi/operators/directions/select_direction_layer/params.py](../../../src/mi/operators/directions/select_direction_layer/params.py)；[src/mi/operators/directions/select_direction_layer/spec.py](../../../src/mi/operators/directions/select_direction_layer/spec.py)。
