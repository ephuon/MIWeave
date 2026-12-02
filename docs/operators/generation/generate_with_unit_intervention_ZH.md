# `generate_with_unit_intervention`

[English](generate_with_unit_intervention.md) | [中文](generate_with_unit_intervention_ZH.md)

在生成过程中执行神经元干预计划。

## 最小用法

data 同 generate_text。可选 planlist 只接受 kind:unit，schedule 必须 prompt_only/decode_only/all_generation_steps；省略计划可做基线。

**当前限制：** 此包装器没有实现 repetition_penalty/stop。greedy 路径直接调用公共实现，非默认抽样参数不改变 argmax；建议 greedy 仍用 temperature=1、top_k=0、top_p=1、单返回。unit token 只支持 all_valid/last/整数位置/位置列表。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/h_neurons/h_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: generate_suppressed
  operator: generate_with_unit_intervention
  inputs:
    data: $env.data.generation_prompts
    planlist: $steps.suppress_h_neurons.planlist
  params:
    strategy: greedy
    max_new_tokens: 50
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `planlist` | `InterventionPlanList` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `generations` | `GenerationTable` | 是；任务分支差异以下文为准 |

generations 为 GenerationTable，布局同 generate_text。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `strategy` | `"greedy"` / `"sample"` | 必填 | greedy 取最高 logit；sample 在过滤后的概率分布中抽样。 |
| `max_new_tokens` | integer；>0 | 必填 | 每条返回序列最多新增的 token 数，不含 prompt；遇 EOS 可提前结束。 |
| `temperature` | number；>0.0 | `1.0` | 仅 sample：logits 除以正 temperature；越小越集中。 |
| `top_p` | number；>0.0；≤1.0 | `1.0` | 仅 sample：累计概率 nucleus 阈值 (0,1]，1 不过滤；这是可自定义参数。 |
| `top_k` | integer；≥0 | `0` | 仅 sample：0 不过滤，否则只保留最高 k 项，超过词表时截至词表大小。 |
| `repetition_penalty` | number；>0.0 | `1.0` | 当前包装器移除此参数，任何合法正值都不影响生成；没有实际重复惩罚。 |
| `num_return_sequences` | integer；>0 | `1` | 每条输入生成的序列数，各 return_index 使用独立派生种子。 |
| `stop` | list[string] | `[]` | 当前包装器移除此列表，不按字符串停止；实际强制 stop_on_eos:true。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

委托 generate_text，频率惩罚固定 0，EOS 停止固定 true。prompt_only 干预 prompt 前向；decode_only 干预后续前向；all_generation_steps 覆盖两者。可接多个计划和 no-op，但全部共同执行。

### 源码位置

[src/mi/operators/generation/generate_with_unit_intervention/operator.py](../../../src/mi/operators/generation/generate_with_unit_intervention/operator.py)；[src/mi/operators/generation/generate_with_unit_intervention/params.py](../../../src/mi/operators/generation/generate_with_unit_intervention/params.py)；[src/mi/operators/generation/generate_with_unit_intervention/spec.py](../../../src/mi/operators/generation/generate_with_unit_intervention/spec.py)。
