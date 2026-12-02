# `attribute_select_units`

[English](attribute_select_units.md) | [中文](attribute_select_units_ZH.md)

对 masked-target 神经元归因，并直接筛选超过相对阈值的单元。

## 最小用法

data 每条含 input、target；input 恰好包含一个模型 mask，target 编码后恰好一个 token。保留所需 groups。

**当前限制：** 输出是逐记录选择；当前 define_intervention 不识别 records 布局，不能直接把该 selection 传给它。需要汇总时必须由用户明确聚合规则。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/knowledge_neurons/knowledge_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: attribute
  operator: attribute_select_units
  inputs:
    data: $env.data.pararel_prompts
  params:
    baseline: zero
    steps: 20
    integration_rule: riemann_right
    threshold_ratio: 0.2
    emit_diagnostics: true
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `diagnostics` | `AttributionDiagnostics` | 否；启用条件见下文 |
| `selection` | `Selection` | 是；任务分支差异以下文为准 |

selection 是 Selection，payload.records 每项含 record_id、group_values、layers（层号→神经元索引数组）。diagnostics 仅在 emit_diagnostics=true 时存在。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | `"mlp.post_activation"` | 固定为 mlp.post_activation；读取进入 MLP 输出投影的神经元向量。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 遍历全部 block；列表指定从 0 开始的 block 层号。 |
| `token_selector` | `TokenSelectorParams` 对象（见嵌套定义） 或 null | `null` | 当前归因实现不读取此参数；始终使用输入中唯一的 mask 位置。不要用它改变归因位置。 |
| `objective` | `"target_probability"` | `"target_probability"` | 固定为 target_probability：对 mask 位置目标 token 的 softmax 概率归因。 |
| `method` | `"integrated_gradients"` / `"activation"` | `"integrated_gradients"` | integrated_gradients：沿零到实测激活的直线路径积分概率梯度；activation：直接输出 mask 位置原始有符号激活。 |
| `baseline` | `"zero"` 或 null | `null` | IG 使用 zero；省略时有效值为 zero。activation 模式禁止显式填写此字段，即使为 null。 |
| `steps` | integer；≥2 或 null | `null` | IG 积分点数，省略时有效值 20；至少 2。activation 模式禁止显式填写。 |
| `integration_batch_size` | integer；>0 或 null | `null` | 每次同时计算的积分点数；null 时使用 steps。不是数据样本 batch size。activation 模式禁止显式填写。 |
| `integration_rule` | `"riemann_right"` / `"riemann_left"` 或 null | `null` | riemann_right 使用 1/S…1；riemann_left 使用 0…(S-1)/S。IG 省略时使用 riemann_right；activation 模式禁止显式填写。 |
| `emit_diagnostics` | boolean | `false` | true 额外输出 diagnostics，保存完整归因、基线激活和目标位置全词表 logits 的张量 sidecar；false 只保留稀疏选择。 |
| `threshold_ratio` | number；>0.0；≤1.0 | 必填 | 对每条记录的全部选中层取有符号最大分数 M，保留 score ≥ threshold_ratio × M 的单元；不是 top-k，也不按层分别归一化。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `TokenSelectorParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` 或 null | `null` | last 取最后有效 token；span 取命名区间；all_valid 取全部有效 token；null 与其他字段组合解析，实际支持范围以本页规则为准。 当前本算子不读取整个 token_selector，对实际位置无影响。 |
| `field` | string 或 null | `null` | mode:span 的命名区间字段；必须在数据中声明。 当前本算子不读取整个 token_selector，对实际位置无影响。 |
| `position` | `"last"` / `"all"` 或 null | `null` | last 取所选范围最后位置；all 保留全部位置；具体组合优先级见本页。 当前本算子不读取整个 token_selector，对实际位置无影响。 |
| `scope` | `"input"` / `"prefill"` / `"generated"` 或 null | `null` | 声明可选 input/prefill/generated；本页相关采集实现未据此切换执行阶段。 当前本算子不读取整个 token_selector，对实际位置无影响。 |

### 执行规则与组合约束

归因算法与 attribute_units 相同，但在同一步内按每条记录跨层最大值筛选，不持久化完整分数表。

### 源码位置

[src/mi/operators/attribution/attribute_select_units/operator.py](../../../src/mi/operators/attribution/attribute_select_units/operator.py)；[src/mi/operators/attribution/attribute_select_units/params.py](../../../src/mi/operators/attribution/attribute_select_units/params.py)；[src/mi/operators/attribution/attribute_select_units/spec.py](../../../src/mi/operators/attribution/attribute_select_units/spec.py)。
