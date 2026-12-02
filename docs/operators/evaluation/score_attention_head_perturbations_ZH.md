# `score_attention_head_perturbations`

[English](score_attention_head_perturbations.md) | [中文](score_attention_head_perturbations_ZH.md)

逐头扰动注意力激活，测量输出分布的变化。

## 最小用法

data 为单窗口输入；模型适配器需支持请求 stage 的注意力 head 替换。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/safety_head_attribution/safety_head_attribution.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: score_ships
  operator: score_attention_head_perturbations
  inputs:
    data: $env.data.harmful_prompts
  params:
    layers: all
    heads: all
    stage: q_pre_rope
    mode: scale
    scale_factor: 1.0e-05
    metric: forward_kl
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `scores` | `HeadPerturbationScoreTable` | 是；任务分支差异以下文为准 |

scores 为 HeadPerturbationScoreTable，rows 含 record_id、layer、head、score、stage。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layers` | `"all"` 或 list[integer；≥0] | 必填 | all 或显式层号列表。 |
| `heads` | `"all"` 或 list[integer；≥0] | 必填 | all 或非空、不重复、有效 head 索引列表。 |
| `stage` | `"q_pre_rope"` / `"k_pre_rope"` / `"value_head_output"` | 必填 | q_pre_rope：Q 旋转前；k_pre_rope：K 旋转前；value_head_output：V head 输出。 |
| `mode` | `"zero"` / `"scale"` | 必填 | zero 将选中 head 整体置零；scale 乘 scale_factor。 |
| `scale_factor` | number | `0.0` | scale 的乘数，zero 不使用。 |
| `metric` | `"next_token_kl"` / `"forward_kl"` / `"score_delta"` | 必填 | next_token_kl 在最后有效位置计算 KL(基线\|\|扰动)；forward_kl 在全部有效位置平均同一 KL；score_delta 是全部有效位置/词表 logits 的平均绝对变化，不是标签任务分数差。 |
| `epsilon` | number；>0.0 | `1e-12` | 仅作负 KL 数值容忍阈值（至少容忍 1e-6），不是给概率加的平滑项。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

每条记录先做基线，再逐个 layer/head 单独扰动评分，不累积 head 干预。

### 源码位置

[src/mi/operators/evaluation/score_attention_head_perturbations/operator.py](../../../src/mi/operators/evaluation/score_attention_head_perturbations/operator.py)；[src/mi/operators/evaluation/score_attention_head_perturbations/params.py](../../../src/mi/operators/evaluation/score_attention_head_perturbations/params.py)；[src/mi/operators/evaluation/score_attention_head_perturbations/spec.py](../../../src/mi/operators/evaluation/score_attention_head_perturbations/spec.py)。
