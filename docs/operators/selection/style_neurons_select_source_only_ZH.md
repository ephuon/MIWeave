# `style_neurons.select_source_only`

[English](style_neurons_select_source_only.md) | [中文](style_neurons_select_source_only_ZH.md)

根据两组激活频率筛选只属于源风格的神经元。

## 最小用法

frequency 必须是 mlp.nonlinearity_output 的分组频率，source_group/target_group 都存在，且坐标轴完整。

**当前限制：** 最终单元数最多 k，不保证恰好 k；下游风格解码的数据应属于此 source_group。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/sneuron.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: selection
  operator: style_neurons.select_source_only
  inputs:
    frequency: $steps.frequency.frequency
  params:
    source_group: positive
    target_group: negative
    k: 3
    ranking: pairwise_difference
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `frequency` | `GroupedNeuronScores` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `selection` | `Selection` | 是；任务分支差异以下文为准 |

selection 为全局 Selection（component、layers），附 group_dimension/source_group/target_group；不是 groups→layers 布局。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `source_group` | string 或 integer 或 boolean | 必填 | 源风格的实际分组值（保留原始类型），不是分组字段名。 |
| `target_group` | string 或 integer 或 boolean | 必填 | 目标风格的实际分组值，须不同于 source_group。 |
| `k` | integer；>0 | 必填 | 两组各自的排名截取数，正整数且不超过全部单元数。 |
| `ranking` | `"style_activation"` / `"pairwise_difference"` | `"style_activation"` | style_activation 各按自己的正频率取 top-k，需各有至少 k 个正值；pairwise_difference 分别按 source−target、target−source 排名，允许负值。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

源侧 top-k 集合减去目标侧 top-k 集合，排序后返回；结果为空时报错。同分按 layer、neuron 升序。

### 源码位置

[src/mi/operators/selection/style_neurons_select_source_only/operator.py](../../../src/mi/operators/selection/style_neurons_select_source_only/operator.py)；[src/mi/operators/selection/style_neurons_select_source_only/params.py](../../../src/mi/operators/selection/style_neurons_select_source_only/params.py)；[src/mi/operators/selection/style_neurons_select_source_only/spec.py](../../../src/mi/operators/selection/style_neurons_select_source_only/spec.py)。
