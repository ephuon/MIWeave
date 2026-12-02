# `select_activation_change_units`

[English](select_activation_change_units.md) | [中文](select_activation_change_units_ZH.md)

比较兼容模型的激活差异，筛选变化最大的神经元。

## 最小用法

model 为目标模型，reference_model 为参考模型；两者须共享可对齐的 tokenizer/MLP 单元坐标。data 每条一个输入窗口。

**当前限制：** completion 比较共享的目标模型续写，不是分别生成两段文本再按位置相减。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/safety_neuron/safety_neuron.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: find_safety_neurons
  operator: select_activation_change_units
  inputs:
    data: $env.data.harmless_prompts
    reference_model: $env.model
    model: $env.models.dpo
  params:
    max_new_tokens: 128
    stop_on_eos: true
    selection:
      mode: top_fraction
      fraction: 0.05
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `reference_model` | `ModelHandle` | 是 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `scores` | `UnitChangeScoreTable` | 是；任务分支差异以下文为准 |
| `selection` | `NeuronSelection` | 是；任务分支差异以下文为准 |

scores 为 UnitChangeScoreTable，rows 含 layer、neuron、rms_change、rank、selected；selection 为全局 NeuronSelection，payload.layers 为层号→索引数组，另含双方模型及数据来源。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | `"mlp.post_activation"` | 固定为 mlp.post_activation。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 或显式层号列表；对两模型相同坐标比较。 |
| `token_scope` | `"prompt_all"` / `"prompt_last"` / `"completion"` | `"completion"` | prompt_all：全部 prompt token；prompt_last：prompt 最后一个；completion：先由目标模型 greedy 生成，再让两模型 teacher-force 相同序列，比较生成 token 的激活。 |
| `max_new_tokens` | integer；>0 或 null | `null` | 仅 completion 使用，省略时有效 128；prompt 模式禁止显式提供，包含 null。 |
| `stop_on_eos` | boolean 或 null | `null` | 仅 completion 使用，省略时有效 true；prompt 模式禁止显式提供。 |
| `selection` | `TopKUnitChangeSelectionParams` 对象（见嵌套定义） 或 `TopFractionUnitChangeSelectionParams` 对象（见嵌套定义） | 必填 | 必填判别对象：{mode:top_k,k:正整数} 或 {mode:top_fraction,fraction:(0,1]}。见下方组合。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `TopFractionUnitChangeSelectionParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"top_fraction"` | 必填 | 固定 top_fraction，按全部单元数量比例取排名前项。 |
| `fraction` | number；>0.0；≤1.0 | 必填 | (0,1]，选择 ceil(全部候选坐标数×fraction)。 |

#### `TopKUnitChangeSelectionParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"top_k"` | 必填 | 固定 top_k。 |
| `k` | integer；>0 | 必填 | 正整数，至多选择全部候选坐标数。 |

### 执行规则与组合约束

逐单元计算 reference−target 的差，在所有记录/所选 token 上求 RMS。跨所有层和神经元统一降序排名，同分按 layer、neuron。top_k 截至总单元数，top_fraction 取 ceil(总数×fraction)。

### 方法参考

[*Towards Understanding Safety Alignment: A Mechanistic Perspective from Safety Neurons*](https://arxiv.org/abs/2406.14144)；[`6fc81b224e2dc317be612dd63bb196986ffa6417`](https://github.com/THU-KEG/SafetyNeuron/commit/6fc81b224e2dc317be612dd63bb196986ffa6417)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/selection/select_activation_change_units/operator.py](../../../src/mi/operators/selection/select_activation_change_units/operator.py)；[src/mi/operators/selection/select_activation_change_units/params.py](../../../src/mi/operators/selection/select_activation_change_units/params.py)；[src/mi/operators/selection/select_activation_change_units/spec.py](../../../src/mi/operators/selection/select_activation_change_units/spec.py)。
