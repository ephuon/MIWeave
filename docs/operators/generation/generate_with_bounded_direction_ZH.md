# `generate_with_bounded_direction`

[English](generate_with_bounded_direction.md) | [中文](generate_with_bounded_direction_ZH.md)

在限定次数的生成前向中施加方向干预。

## 最小用法

directions 为同模型的 ResidualDirectionSet，指定 source_layer 存在且方向非零，方向 tokenizer 指纹匹配。data 普通单输入。

**当前限制：** repetition_penalty 与 stop 当前不传入公共生成器。trace.applied 表示调度范围内，不代表 strength 非零或本次实际改变了向量。 方向 decode 在无 KV cache 的完整序列重算路径中当前定位到首 token；有缓存单 token 路径才对应当前 token。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: invert_with_harmfulness
  operator: generate_with_bounded_direction
  inputs:
    data: $env.data.inversion_prompts
    directions: $steps.fit_harmfulness.centroids
  params:
    source_layer: 20
    target_layers:
    - 20
    target_component: layer.input
    strength: -1.0
    prefill_tokens:
      span_field: intervention_prefix_span
    max_generation_forwards: 3
    strategy: greedy
    max_new_tokens: 400
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `directions` | `ContrastiveCentroidDirectionSet` / `ResidualDirectionSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `generations` | `GenerationTable` | 是；任务分支差异以下文为准 |
| `trace` | `DirectionScheduleTrace` | 是；任务分支差异以下文为准 |

generations 为 GenerationTable；trace 始终输出 DirectionScheduleTrace，按 record/return_index/forward_index 标记 applied/skipped、source/target_layers、phase。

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
| `source_layer` | integer；≥0 | 必填 | 从 directions 中选择哪层拟合方向；不会在此重新拟合。 |
| `target_layers` | list[integer；≥0] | 必填 | 实际施加方向的非空唯一层号列表；可与 source_layer 不同。 |
| `target_component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input：block 前 residual；layer.output：block 后 residual。 |
| `strength` | number | 必填 | 直接乘源方向的有限强度；负值反向，0 不修改。 |
| `prefill_tokens` | 自定义结构（见说明） | 必填 | prompt 前向的位置选择：null/all_valid/{mode:all_valid}，或 {mode:from_span_start,field:steering_boundary} / {mode:span,field:answer_span}；命名区间须声明。当前不接受 last/整数/位置列表。 |
| `max_generation_forwards` | integer；>0 或 `"all"` | 必填 | all 覆盖整个生成；正整数 N 只覆盖 forward_index=0…N−1，0 是完整 prompt，1 开始为 decode，不是仅算新增 token 的次数。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

为每个 target_layer 构造同一源方向加法计划，再委托 generate_text。每条返回序列单独从 forward_index=0 计数；EOS 强制停止。

### 源码位置

[src/mi/operators/generation/generate_with_bounded_direction/operator.py](../../../src/mi/operators/generation/generate_with_bounded_direction/operator.py)；[src/mi/operators/generation/generate_with_bounded_direction/params.py](../../../src/mi/operators/generation/generate_with_bounded_direction/params.py)；[src/mi/operators/generation/generate_with_bounded_direction/spec.py](../../../src/mi/operators/generation/generate_with_bounded_direction/spec.py)。
