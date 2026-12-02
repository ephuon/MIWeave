# `select_lape`

[English](select_lape.md) | [中文](select_lape_ZH.md)

根据分组激活概率的熵筛选组特异神经元。

## 最小用法

frequency 为 GroupedNeuronScores，values 形状 [group,layer,neuron]，概率有限且在 [0,1]；至少两个分组，坐标不能重复。

**当前限制：** 同一单元可以分给多个组；请求数大于合格候选数时可能纳入被屏蔽坐标，小比例也可能 round 成 0。最终各组选择数不保证等于请求数。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/language_specific_neurons/language_specific_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: language_specific_neurons
  operator: select_lape
  inputs:
    frequency: $steps.activation_frequency.frequency
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `frequency` | `GroupedNeuronScores` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `selection` | `Selection` | 是；任务分支差异以下文为准 |

selection 为按组的 Selection：payload.group_dimension、groups→层号→索引数组，并含 selected_coordinate_count 和两个实际阈值。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `filter_rate` | number；≥0.0；<1.0 | `0.95` | 全体频率值的筛选分位位置 [0,1)；候选单元至少有一组频率严格大于对应阈值。 |
| `top_rate` | number；>0.0；≤1.0 | `0.01` | 请求选择 round(层数×单元数×比例) 个低熵坐标，范围 (0,1]，不是候选集合的比例。 |
| `activation_bar_ratio` | number；≥0.0；<1.0 | `0.95` | 全体频率值的分配阈值分位位置 [0,1)；选中单元分配给频率严格超过此阈值的每个组。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先把同一单元在不同组的频率归一化成组分布，计算熵。非候选熵置为 Infinity，再取全局最低熵的请求数量。分位数实现为排序后第 clamp(round(N×rate),1,N) 个值，不做线性插值。

### 源码位置

[src/mi/operators/selection/select_lape/operator.py](../../../src/mi/operators/selection/select_lape/operator.py)；[src/mi/operators/selection/select_lape/params.py](../../../src/mi/operators/selection/select_lape/params.py)；[src/mi/operators/selection/select_lape/spec.py](../../../src/mi/operators/selection/select_lape/spec.py)。
