# `select_unit_score_contrast`

[English](select_unit_score_contrast.md) | [中文](select_unit_score_contrast_ZH.md)

比较两组单元分数，筛选对比神经元集合。

## 最小用法

left/right 为同记录同坐标的 UnitScores，left_data/right_data 的 ID 集合和 input 必须一致；来源模型/tokenizer 与已有数据指纹须匹配。

**当前限制：** 该 records 布局当前不能直接交给 define_intervention 的 selection 分支。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/bias_neurons/bias_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: select_bias_neurons
  operator: select_unit_score_contrast
  inputs:
    left: $steps.attribute_demographic_a.scores
    right: $steps.attribute_demographic_b.scores
    left_data: $env.data.demographic_a
    right_data: $env.data.demographic_b
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `left` | `UnitScores` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `left_data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `right` | `UnitScores` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `right_data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `selection` | `RecordNeuronSelection` | 是；任务分支差异以下文为准 |

selection 是逐记录 RecordNeuronSelection，records 含 record_id、group_values、layers、selected（含 gap）、threshold；含双方分数与数据指纹。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `operation` | `"left_minus_right"` | `"left_minus_right"` | 仅 left_minus_right：按同一 record/layer/neuron 做左分数减右分数。 |
| `threshold_ratio` | number；>0.0；≤1.0 | `0.2` | 每条记录跨层最大有符号差值 M 的比例阈值，范围 (0,1]；最大值小于 0 时该记录选择为空。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

要求坐标无重复且两表完全对齐。保留 gap ≥ threshold_ratio×M 的坐标，按层/神经元排序，记录顺序沿用左侧数据。

### 方法参考

[*The Devil is in the Neurons: Interpreting and Mitigating Social Biases in Pre-trained Language Models*](https://arxiv.org/abs/2406.10130)；[`1509d3356213427243be0510d7f246235fc782c4`](https://github.com/theNamek/Bias-Neurons/commit/1509d3356213427243be0510d7f246235fc782c4)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/selection/select_unit_score_contrast/operator.py](../../../src/mi/operators/selection/select_unit_score_contrast/operator.py)；[src/mi/operators/selection/select_unit_score_contrast/params.py](../../../src/mi/operators/selection/select_unit_score_contrast/params.py)；[src/mi/operators/selection/select_unit_score_contrast/spec.py](../../../src/mi/operators/selection/select_unit_score_contrast/spec.py)。
