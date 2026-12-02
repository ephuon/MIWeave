# `score_direction_projection`

[English](score_direction_projection.md) | [中文](score_direction_projection_ZH.md)

测量回答区间均值或整个输入末位置在方向上的投影。

## 最小用法

data 为带区间的单输入，direction 是同 hidden 宽度的一维方向；建议显式核对模型/来源坐标。

**当前限制：** last 分支的选择范围是整个输入；若需回答区间均值用 mean_span。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/persona_vectors/persona_vectors.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: monitor_evil_projection
  operator: score_direction_projection
  inputs:
    data: $env.data.monitoring_records
    direction: $steps.choose_evil_layer.direction
  params:
    component: layer.output
    layer: 19
    span_field: response_span
    token_reduction: mean_span
    projection: dot_over_direction_norm
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `direction` | `ResidualDirection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `projections` | `DirectionProjectionTable` | 是；任务分支差异以下文为准 |

projections 为 DirectionProjectionTable，每行 record_id、layer、projection、groups。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"layer.output"` | 必填 | 固定 layer.output，即完整 block 后 residual。 |
| `layer` | integer；≥0 | 必填 | 实际采集层号，应与方向来源匹配。 |
| `span_field` | string | 必填 | mean_span 使用的命名区间字段。 |
| `token_reduction` | `"mean_span"` / `"last"` | 必填 | mean_span 平均 span_field 内 token；last 取整个有效输入最后 token，当前不是区间最后 token，span_field 在此分支不用。 |
| `projection` | `"dot_over_direction_norm"` / `"cosine"` | 必填 | dot_over_direction_norm=(h·d)/\|\|d\|\|；cosine=(h·d)/(\|\|h\|\|\|\|d\|\|)，分母下限 1e-30。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先按所选 token 得到记录向量，再与方向计算投影；不修改模型、不自动按 group 聚合。

### 源码位置

[src/mi/operators/evaluation/score_direction_projection/operator.py](../../../src/mi/operators/evaluation/score_direction_projection/operator.py)；[src/mi/operators/evaluation/score_direction_projection/params.py](../../../src/mi/operators/evaluation/score_direction_projection/params.py)；[src/mi/operators/evaluation/score_direction_projection/spec.py](../../../src/mi/operators/evaluation/score_direction_projection/spec.py)。
