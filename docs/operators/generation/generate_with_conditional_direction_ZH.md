# `generate_with_conditional_direction`

[English](generate_with_conditional_direction.md) | [中文](generate_with_conditional_direction_ZH.md)

在首次 prompt 前向判定条件并锁存结果，触发后施加行为方向。

## 最小用法

condition/behavior 为同模型、同 tokenizer、非零的一维方向；data 普通单输入。behavior 坐标必须严格晚于 condition：按层号、同层 input 在 output 前排序。

**当前限制：** strength=0 可能跳过整条计划，因此 canonical 不保证仍有条件诊断行。不能把 decisions 的多行理解为每步重新分类。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/conditional_activation_steering/conditional_activation_steering.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: generate_cast
  operator: generate_with_conditional_direction
  inputs:
    data: $env.data.generation_prompts
    condition: $steps.fit_harmful_condition.direction
    behavior: $steps.fit_refusal_direction.direction
  params:
    condition_layer: 12
    condition_component: layer.input
    condition_reduction: mean_valid
    comparator: greater_than
    threshold: 0.043
    behavior_layer: 15
    behavior_component: layer.input
    strength: 1.5
    schedule: prefill_and_decode
    strategy: greedy
    max_new_tokens: 128
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `behavior` | `ResidualDirection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `condition` | `ResidualDirection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `decisions` | `ConditionDecisionTable` | 是；任务分支差异以下文为准 |
| `generations` | `GenerationTable` | 是；任务分支差异以下文为准 |

generations 为 GenerationTable；decisions 为 ConditionDecisionTable，canonical 含各 forward 的同一锁存 score/active/threshold，ibm_cast 另有兼容数值证据。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `condition_layer` | integer；≥0 | 必填 | 读取条件表示的层号。 |
| `condition_component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 为 block 前，layer.output 为 block 后；与 condition 来源坐标保持一致。 |
| `condition_reduction` | `"mean_valid"` | 必填 | 固定 mean_valid：首次 prompt 前向对有效 token 平均。 |
| `score_transform` | `"tanh_projection_cosine"` | `"tanh_projection_cosine"` | 固定 tanh_projection_cosine：score=cos(h,tanh(P_d h))，P_d=ddᵀ/(d·d)，不是 tanh(cos(h,d))。 |
| `comparator` | `"greater_than"` / `"greater_or_equal"` / `"less_than"` / `"less_or_equal"` | 必填 | greater_than 为 >；greater_or_equal 为 ≥；less_than 为 <；less_or_equal 为 ≤。 |
| `threshold` | number | 必填 | 上述 score 的比较阈值；不是分类概率。 |
| `behavior_layer` | integer；≥0 | 必填 | 施加行为方向的层号，必须晚于条件坐标。 |
| `behavior_component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 或 layer.output。 |
| `strength` | number | 必填 | 触发时乘 behavior 方向的有限强度；0 为 no-op，负数反向。 |
| `schedule` | `"prefill_and_decode"` | 必填 | 固定 prefill_and_decode：触发后覆盖 prompt 及后续 decode。 |
| `strategy` | `"greedy"` | 必填 | 固定 greedy。 |
| `max_new_tokens` | integer；>0 | 必填 | 新增 token 上限；遇 EOS 停止。 |
| `numeric_mode` | `"canonical"` / `"ibm_cast"` | `"canonical"` | canonical 使用共享 hook/生成器；ibm_cast 使用原生 Transformers generate 与兼容数值流程，额外限制见下方。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

在首次条件坐标计算一次分数并锁存 active；本条序列后续 decode 不重算判定。active 时在后方坐标加行为方向；各记录独立重置条件状态。

ibm_cast 要求 Transformers Llama、单进程/不分片、default_batch_size:1、模型参数同设备且 dtype 为 float16/float32；tokenizer.model_input_names 必须为 [input_ids,attention_mask]。条件和行为组件都必须 layer.input，比较只能 greater_than/less_than。生成数据 special_tokens:none、padding:none、overflow:error，需 EOS；环境不能已占用 Python profiler。

### 源码位置

[src/mi/operators/generation/generate_with_conditional_direction/operator.py](../../../src/mi/operators/generation/generate_with_conditional_direction/operator.py)；[src/mi/operators/generation/generate_with_conditional_direction/params.py](../../../src/mi/operators/generation/generate_with_conditional_direction/params.py)；[src/mi/operators/generation/generate_with_conditional_direction/spec.py](../../../src/mi/operators/generation/generate_with_conditional_direction/spec.py)。
