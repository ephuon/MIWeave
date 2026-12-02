# `score_activation_replacements`

[English](score_activation_replacements.md) | [中文](score_activation_replacements_ZH.md)

在指定激活替换下计算语言模型损失，可另跑基线进行比较。

## 最小用法

replacements 为 ActivationReplacementSet，targets 非空，每项含 layer、token_selector、features:[{feature_index,reference_value}]；已有模型/tokenizer 指纹须匹配。

**当前限制：** feature_index 是 residual 特征维，不是 MLP 神经元。返回计划是此算子的专用替换描述，不能假定通用 generate_text 支持。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/massive_activations/massive_activations.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: zero_massive_activations
  operator: score_activation_replacements
  inputs:
    data: $env.data.wikitext
    replacements: $env.assets.llama2_7b_massive_replacements
  params:
    replacement: zero
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `replacements` | `ActivationReplacementSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `planlist` | `InterventionPlanList` | 是；任务分支差异以下文为准 |
| `scores` | `ScoreTable` | 是；任务分支差异以下文为准 |

scores 为逐记录 ScoreTable，含 mean_nll、perplexity、token_count、groups；planlist 记录专用 activation_replacement 计划与来源。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `replacement` | `"zero"` / `"reference"` | 必填 | zero 将目标特征写 0；reference 写目标中 reference_value。 |
| `metrics` | list[`"mean_nll"` / `"perplexity"`] | `["mean_nll","perplexity"]` | 当前未读取；始终同时输出 mean_nll、perplexity。 |
| `group_by` | string 或 null | `null` | 当前未读取；只复制记录 groups，不生成分组指标。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先在原模型捕获 layer.output，按目标 selector 定位 token，再同时挂载所有替换并 teacher-force 评分。first_valid 取首有效位置；max_abs_token 在所有 token×特征中取最大绝对值对应 token，skip_if_first:true 时遇首 token 则跳过此目标。

### 源码位置

[src/mi/operators/evaluation/score_activation_replacements/operator.py](../../../src/mi/operators/evaluation/score_activation_replacements/operator.py)；[src/mi/operators/evaluation/score_activation_replacements/params.py](../../../src/mi/operators/evaluation/score_activation_replacements/params.py)；[src/mi/operators/evaluation/score_activation_replacements/spec.py](../../../src/mi/operators/evaluation/score_activation_replacements/spec.py)。
