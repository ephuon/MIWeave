# `score_weight_outliers`

[English](score_weight_outliers.md) | [中文](score_weight_outliers_ZH.md)

按指定统计量查找 MLP 输出投影权重中的异常值。

## 最小用法

只需 model，无 data；模型需公开标准布局 [residual_output,MLP_input_neuron] 的 MLP 输出投影权重。

**当前限制：** entry_relative/axis_max_mean_ratio 的当前实现与其名称暗示的相对量不一致；只按本页实际公式解释。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/systematic_outliers/systematic_outliers.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: score_down_projection_weight_entries
  operator: score_weight_outliers
  params:
    parameter: mlp.output_projection
    layers: all
    statistic: entry_absolute
    axis: output
    denominator_epsilon: 0.0
    top_k_per_layer: 3
    max_outliers_per_layer: 64
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `outliers` | `WeightOutlierTable` | 是；任务分支差异以下文为准 |

outliers 为 WeightOutlierTable，rows 含 layer、coordinate、magnitude、baseline、threshold。entry 模式 coordinate 两维，轴最大模式为一维。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `parameter` | `"mlp.output_projection"` | 必填 | 固定 mlp.output_projection。 |
| `layers` | `"all"` 或 list[integer；≥0] | 必填 | all 或指定层列表。 |
| `statistic` | `"entry_absolute"` / `"column_max_absolute"` / `"entry_relative"` / `"axis_max_mean_ratio"` | 必填 | entry_absolute 和 entry_relative 当前都直接使用逐元素绝对权重；column_max_absolute 与 axis_max_mean_ratio 当前都按 axis 先取最大绝对值，不返回比值统计。 |
| `axis` | `"input"` / `"output"` / `"row"` / `"column"` | 必填 | input/column 对输出维 dim=0 取最大，得到各输入列；output/row 对输入维 dim=1 取最大，得到各输出行。entry_* 分支不使用 axis。 |
| `threshold_multiplier` | number；>0.0 | `1000.0` | 实际阈值=乘数×(statistic 的均值+denominator_epsilon)。 |
| `denominator_epsilon` | number；≥0.0 | `1e-12` | 加到均值基线上的非负量，当前没有逐元素相除操作。 |
| `top_k_per_layer` | integer；>0 | 必填 | 每层最多返回的高值条目数。 |
| `max_outliers_per_layer` | integer；>0 或 null | `null` | 可选附加上限，实际取两种上限较小值。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

按实际 statistic ≥ threshold 筛选；幅度降序、展平坐标升序，最多返回上限个。

### 源码位置

[src/mi/operators/evaluation/score_weight_outliers/operator.py](../../../src/mi/operators/evaluation/score_weight_outliers/operator.py)；[src/mi/operators/evaluation/score_weight_outliers/params.py](../../../src/mi/operators/evaluation/score_weight_outliers/params.py)；[src/mi/operators/evaluation/score_weight_outliers/spec.py](../../../src/mi/operators/evaluation/score_weight_outliers/spec.py)。
