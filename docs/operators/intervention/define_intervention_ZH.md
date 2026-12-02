# `define_intervention`

[English](define_intervention.md) | [中文](define_intervention_ZH.md)

把单元选择或方向及干预参数组合成可执行干预计划。

## 最小用法

selection 与 direction 必须恰好提供一个。direction 接 ActivationDirection 或 ResidualDirection；当前 selection 只正确处理顶层 layers 或 groups→layers 布局，不识别 records。

**当前限制：** select_units/attribute_select_units 输出 records 布局，当前直接传入会被误当成层字典，执行时失败；静态 Selection 类型检查不能发现。当前共享执行器提取所有 items.plan 并共同应用，不按 group_value 自动分批独立执行；要逐组比较，应显式使用独立步骤和单组计划。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/knowledge_neurons/knowledge_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: suppress_plan
  operator: define_intervention
  inputs:
    selection: $steps.refine.selection
  params:
    component: mlp.post_activation
    action: zero
    tokens: prediction
    schedule: forward
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `direction` | `ActivationDirection` / `ResidualDirection` | 否 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `selection` | `Selection` / `NeuronSelection` / `StyleNeuronSelection` | 否 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `planlist` | `InterventionPlanList` | 是；任务分支差异以下文为准 |

planlist.payload 含 group_dimension、items:[{group_value,plan}]、planlist_fingerprint；unit plan 的 target.layers 必须为层号字符串→神经元索引列表。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

只构造计划；不在此步骤运行或修改模型。计划由下游消费时生效。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"add"` / `"zero"` / `"scale"` 或 null | `null` | action 的旧名称；同时提供时必须同值。 |
| `action` | `"add"` / `"zero"` / `"scale"` 或 null | `null` | add：对方向做加法，必须传 direction 和 strength；zero：神经元置零，传 selection；scale：神经元乘 factor，传 selection。必须明确选择。 |
| `strength` | number 或 null | `null` | 仅 add 使用的有限实数，0 是 no-op，负数反向添加；zero/scale 禁止。 |
| `factor` | number；>0.0 或 null | `null` | 仅 scale 的正乘数；0 不合法，置零请用 action:zero。 |
| `scope` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` 或 null | `null` | schedule 兼容名；与 schedule/apply_during 同时提供必须同值。 |
| `position` | `"front"` / `"mid"` / `"back"` 或 null | `null` | alignment 的兼容旧名，不是 token 索引。 |
| `tokens` | 自定义结构（见说明） | `"all_valid"` | 记录到计划中的 token 选择；direction 与 unit 消费器支持不同，完整形式见下方。不能从参数 Any 推断任意值可运行。 |
| `component` | `"mlp.post_activation"` / `"mlp.nonlinearity_output"` 或 null | `null` | selection 的神经元组件；可用 mlp.post_activation 或 mlp.nonlinearity_output；省略继承 selection.component，再省略用 mlp.post_activation。direction 输入禁止此字段，用 target_component。 |
| `value` | number 或 null | `null` | scale 的旧 factor 名称，须正数且与 factor 一致；当前 add 不接受 value，应使用 strength。 |
| `apply_during` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` 或 null | `null` | schedule 兼容名，规则同 scope。 |
| `schedule` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` 或 null | `null` | forward 普通评分前向；prompt_only 生成 prompt；decode_only 后续 decode；all_generation_steps 两者。省略时 add 有效用 prompt_only，zero/scale 有效用 forward。 |
| `alignment` | `"front"` / `"mid"` / `"back"` 或 null | `null` | 仅序列方向使用：front 从有效输入前端对齐；mid 居中；back 从末端对齐。省略有效为 front。单向量方向按 tokens 广播。 |
| `target_layer` | integer；≥0 或 null | `null` | 仅方向加法覆盖源层；省略继承 direction.source_layer。神经元目标层来自 selection，禁止设置。 |
| `target_component` | `"layer.input"` / `"layer.output"` / `"attention.output"` / `"mlp.output"` 或 null | `null` | 仅方向加法使用：layer.input 为 block 前 residual；layer.output 为 block 后；attention.output/ mlp.output 为相应子层写回前输出。省略继承方向 source_component；unit 分支当前不使用此字段。 |
| `group_values` | list[string 或 integer 或 boolean] 或 null | `null` | 只为 groups 布局中的指定组构造计划；非空且不能含未知组。direction 禁止；当前无 groups 的 selection 不会按此值过滤。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

只构造 InterventionPlanList，不运行模型。不设置 schedule 时按 action 选择有效默认值。零强度方向保留方向及坐标，is_noop=true。

direction 的 prompt/forward tokens 当前仅接受 null、all_valid、{mode:all_valid}，或 `{mode:from_span_start,field:steering_boundary}`、`{mode:span,field:answer_span}`（兼容 span_field）。from_span_start 从区间起点覆盖后续有效位置。当前此分支不解析 last/整数/位置列表；需单点可声明长度为 1 的命名区间。

单向量方向按解析后的位置广播；序列方向当前忽略这份解析位置，完全按 alignment 对齐自身长度，所以不要用 tokens 进一步裁剪序列方向。序列方向长度不能超过本次前向有效 token 数，KV-cache decode 通常只有一个 token；多 token 序列方向适合 prompt_only。

当前 unit 消费器接受 all_valid、last、整数物理位置、整数位置列表，并要求位置有效。score_targets 另有专用 prediction 支持；subject 等写法不被共享 unit 执行器解析。

方向加法 decode 的共享解析器当前固定给位置 [0]：有 KV cache 的单 token 前向对应当前 token；无 KV cache 的完整序列重算却对应首 token。需要依赖逐步精确位置时，不应把两种执行路径当作等价。

### 源码位置

[src/mi/operators/intervention/define_intervention/operator.py](../../../src/mi/operators/intervention/define_intervention/operator.py)；[src/mi/operators/intervention/define_intervention/params.py](../../../src/mi/operators/intervention/define_intervention/params.py)；[src/mi/operators/intervention/define_intervention/spec.py](../../../src/mi/operators/intervention/define_intervention/spec.py)。
