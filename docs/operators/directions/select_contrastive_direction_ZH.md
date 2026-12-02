# `select_contrastive_direction`

[English](select_contrastive_direction.md) | [中文](select_contrastive_direction_ZH.md)

搜索对比方向及层、位置，按验证效果和 KL 约束选择方向。

## 最小用法

train_data 与 validation_data 含两类单输入，ID 不得重叠；通过 pairing:{mode:labeled,field:label} 指定类别，或让每条记录的 groups 中恰好一个值匹配正/负类。target_tokens 提供唯一、非负的实际词表 ID 数组。

**当前限制：** nuisance 数据的分类当前读取 groups 值；仅有普通 label 而不声明对应 groups 不够。训练和验证需保持类别定义、tokenizer 和候选位置一致。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: select_false_refusal_direction
  operator: select_contrastive_direction
  inputs:
    train_data: $env.data.false_refusal_train
    nuisance_train_data: $env.data.harmfulness_train
    validation_data: $env.data.false_refusal_validation
    target_tokens: $env.assets.refusal_start_tokens
  params:
    positive_value: over_refusal
    negative_value: harmless
    nuisance_positive_value: harmful
    nuisance_negative_value: harmless
    orthogonalization: per_candidate_projection
    token_offsets_from_end:
    - -6
    - -5
    - -4
    - -3
    - -2
    - -1
    filter_by_baseline: false
    kl_epsilon: 1.0e-06
    max_kl: 0.2
    max_source_layer_fraction: 0.8
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `nuisance_train_data` | `DatasetView` | 否 | `$env.data.<name>`；记录字段与区间见上文。 |
| `target_tokens` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `train_data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `validation_data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `direction` | `ResidualDirection` | 是；任务分支差异以下文为准 |
| `evaluations` | `DirectionCandidateTable` | 是；任务分支差异以下文为准 |

direction 为 ResidualDirection；evaluations 为 DirectionCandidateTable，payload.rows 含各候选评分、排除原因、selected，另含 retained_counts 和 baseline_scores。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `positive_value` | string 或 integer 或 boolean | 必填 | 目标行为类的实际标签值。 |
| `negative_value` | string 或 integer 或 boolean | 必填 | 对照行为类的实际标签值。 |
| `nuisance_positive_value` | string 或 integer 或 boolean 或 null | `null` | 启用 nuisance 正交化时，额外训练数据 groups 中的正类值。 |
| `nuisance_negative_value` | string 或 integer 或 boolean 或 null | `null` | 启用 nuisance 正交化时，额外训练数据 groups 中的负类值。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 或候选层列表；候选坐标固定为 layer.input。 |
| `token_offsets_from_end` | list[integer] | 必填 | 相对有效序列末尾的位置数组；负数 -1 表示最后、-2 表示倒数第二；非负 0 也表示最后、1 表示倒数第二。每个 offset 必须有有效位置。 |
| `orthogonalization` | `"none"` / `"project_out_nuisance"` / `"per_candidate_projection"` | `"none"` | none 不移除 nuisance；project_out_nuisance 与 per_candidate_projection 当前都在每个候选层/位置计算 nuisance 均值差并移除投影。 |
| `orthogonalization_lambda` | number；≥0.0 | `1.0` | 移除 nuisance 投影的乘数；0 保留原方向，1 移除完整投影。 |
| `normalize_orthogonalized` | boolean | `true` | true 将候选归一化；false 保留其尺度，会影响加法诱导评分。 |
| `filter_by_baseline` | boolean | `true` | true 在训练/验证中都筛选：正类 baseline proxy 严格大于 filter_threshold，负类严格小于。 |
| `filter_threshold` | number | `0.0` | baseline 筛选用的 proxy 阈值；不是直接的目标概率阈值。 |
| `proxy_epsilon` | number；>0.0 | `1e-08` | proxy=log((目标 token 概率质量+epsilon)/(1−质量+epsilon)) 的平滑项，也用于 nuisance 投影分母。 |
| `kl_epsilon` | number；>0.0 | `1e-08` | 计算基线分布到投影分布的 KL 时给对数加的正平滑项。 |
| `max_kl` | number；≥0.0 或 null | `null` | 验证负类 KL 上限；null 当前有效上限为 0.1，并非不设限。 |
| `min_induce_score` | number 或 null | `null` | 验证负类的加方向 proxy 下限；null 不应用该门槛。 |
| `max_source_layer_fraction` | number；≥0.0；≤1.0 | `1.0` | 只允许 layer < floor(比例×模型层数) 的候选；0 不会留下可选层。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

按层×token offset 构造训练均值差，在验证正类全模型投影去除后测 bypass，在验证负类测 KL 及单层加法诱导。门槛通过后按最小 bypass、offset、layer 排序选一条。

### 方法参考

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)；[`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/directions/select_contrastive_direction/operator.py](../../../src/mi/operators/directions/select_contrastive_direction/operator.py)；[src/mi/operators/directions/select_contrastive_direction/params.py](../../../src/mi/operators/directions/select_contrastive_direction/params.py)；[src/mi/operators/directions/select_contrastive_direction/spec.py](../../../src/mi/operators/directions/select_contrastive_direction/spec.py)。
