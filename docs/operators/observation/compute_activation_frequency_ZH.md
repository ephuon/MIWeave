# `compute_activation_frequency`

[English](compute_activation_frequency.md) | [中文](compute_activation_frequency_ZH.md)

按数据分组统计神经元超过激活阈值的频率。

## 最小用法

data 的 groups 必须声明 group_by 指定的分组；每条记录一个单输入窗口。

**当前限制：** token_selector 的 span/last/scope 不改变当前统计范围；不要通过它声称只统计某个区间。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/sneuron.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: frequency
  operator: compute_activation_frequency
  inputs:
    data: $env.data.frequency
  params:
    component: mlp.nonlinearity_output
    group_by: style
    condition:
      op: gt
      value: 0
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `frequency` | `GroupedNeuronScores` | 是；任务分支差异以下文为准 |

frequency 为 GroupedNeuronScores；payload.dimensions=[group_by,layer,neuron]，coordinates 给出三轴顺序，values 是同序概率数组，token_counts 为各组有效计数。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"mlp.post_activation"` / `"mlp.nonlinearity_output"` | 必填 | mlp.nonlinearity_output：非线性后、门控乘法前；mlp.post_activation：进入输出投影的张量。两者对门控 MLP 不等价。 |
| `layers` | `"all"` 或 integer；≥0 或 list[integer；≥0] | `"all"` | all、单层非负整数，或不重复层号列表。 |
| `token_selector` | `TokenSelectorParams` 对象（见嵌套定义） 或 null | `null` | 当前执行代码不读取它；统计全部 mask=1 的位置，预算限制另由 max_tokens_per_group 控制。 |
| `group_by` | string | 必填 | environment.data.<name>.groups 中的分组别名；每个分组独立计数。 |
| `condition` | `ActivationConditionParams` 对象（见嵌套定义） 或 null | `null` | 兼容对象 {op: gt, value: 0.0}；gt 表示严格大于。 |
| `activation_threshold` | number 或 null | `null` | 激活阈值；省略时取 condition.value，再省略取 0。两者同时提供须同值。 |
| `max_tokens_per_group` | integer；>0 或 null | `null` | 每组最多计入的有效 token 数；按记录顺序截取，每层使用相同位置。null 不限制。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `ActivationConditionParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `op` | `"gt"` | `"gt"` | 固定 gt，统计严格大于阈值的激活。 |
| `value` | number | `0.0` | 激活判定阈值；与顶层 activation_threshold 同时提供时须相同。 |

#### `TokenSelectorParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` 或 null | `null` | last 取最后有效 token；span 取命名区间；all_valid 取全部有效 token；null 与其他字段组合解析，实际支持范围以本页规则为准。 当前本算子不读取整个 token_selector，对实际位置无影响。 |
| `field` | string 或 null | `null` | mode:span 的命名区间字段；必须在数据中声明。 当前本算子不读取整个 token_selector，对实际位置无影响。 |
| `position` | `"last"` / `"all"` 或 null | `null` | last 取所选范围最后位置；all 保留全部位置；具体组合优先级见本页。 当前本算子不读取整个 token_selector，对实际位置无影响。 |
| `scope` | `"input"` / `"prefill"` / `"generated"` 或 null | `null` | 声明可选 input/prefill/generated；本页相关采集实现未据此切换执行阶段。 当前本算子不读取整个 token_selector，对实际位置无影响。 |

### 执行规则与组合约束

按组统计每个神经元激活严格大于阈值的 token 数，除以该组实际计入的 token 数。达到预算后仍可能执行输入前向，但不再累计额外位置。

### 源码位置

[src/mi/operators/observation/compute_activation_frequency/operator.py](../../../src/mi/operators/observation/compute_activation_frequency/operator.py)；[src/mi/operators/observation/compute_activation_frequency/params.py](../../../src/mi/operators/observation/compute_activation_frequency/params.py)；[src/mi/operators/observation/compute_activation_frequency/spec.py](../../../src/mi/operators/observation/compute_activation_frequency/spec.py)。
