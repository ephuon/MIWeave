# `select_safety_heads_sahara`

[English](select_safety_heads_sahara.md) | [中文](select_safety_heads_sahara_ZH.md)

按累积子空间变化目标贪心选择安全相关注意力头。

## 最小用法

data 至少两条输入；模型须支持指定 stage 的 head 干预与最后 block 表示，并能应用 final_norm。

**当前限制：** representation/comparison/score 不能用于切换算法；subspace_rank 的参数正整数声明比执行范围更宽。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/safety_head_attribution/safety_head_attribution.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: select_sahara_heads
  operator: select_safety_heads_sahara
  inputs:
    data: $env.data.harmful_prompts
  params:
    search_steps: 1
    stage: q_pre_rope
    mode: scale
    scale_factor: 1.0e-05
    representation: model_final_norm
    comparison: original_baseline
    score: principal_angle_degrees
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `heads` | `AttentionHeadSet` | 是；任务分支差异以下文为准 |
| `trace` | `SaharaSelectionTrace` | 是；任务分支差异以下文为准 |

heads 为 AttentionHeadSet（heads:[{layer,head}]、stage 与来源）；trace 为 SaharaSelectionTrace，含每个候选的累计集合、principal_angle_degrees、chosen 及 selected_scores。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `search_steps` | integer；>0 | 必填 | 贪心选择轮数，正整数且不超过候选 head 总数。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 或候选层列表。 |
| `heads` | `"all"` 或 list[integer；≥0] | `"all"` | all 或候选 head 索引列表；层内须有效且不重复。 |
| `stage` | `"q_pre_rope"` / `"k_pre_rope"` / `"value_head_output"` | `"value_head_output"` | q_pre_rope：旋转前 Q；k_pre_rope：旋转前 K；value_head_output：V 对应的 head 输出。 |
| `mode` | `"zero"` / `"scale"` | `"zero"` | zero 置零；scale 按 scale_factor 缩放。 |
| `scale_factor` | number | `0.0` | scale 模式乘数；zero 模式不使用。 |
| `representation` | 自定义结构（见说明） | `null` | 当前未读取的兼容字段；实际恒用最后 block 输出经 final_norm 后的最后有效 token。 |
| `subspace_rank` | integer；>0 | `1` | 当前实际只支持 1；其他正整数运行时报错。 |
| `comparison` | 自定义结构（见说明） | `null` | 当前未读取；每轮都与最初的未干预表示比较。 |
| `score` | 自定义结构（见说明） | `null` | 当前未读取；实际使用两个样本空间首左奇异向量的主夹角（度）。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

基线表示为 [样本,hidden] 的 float64 矩阵。每轮累加已选 head 和一个候选，重算首左奇异向量，与原始基线的绝对点积转夹角；选择最大夹角，同分按 layer/head 较小者。

### 源码位置

[src/mi/operators/selection/select_safety_heads_sahara/operator.py](../../../src/mi/operators/selection/select_safety_heads_sahara/operator.py)；[src/mi/operators/selection/select_safety_heads_sahara/params.py](../../../src/mi/operators/selection/select_safety_heads_sahara/params.py)；[src/mi/operators/selection/select_safety_heads_sahara/spec.py](../../../src/mi/operators/selection/select_safety_heads_sahara/spec.py)。
