# `score_activation_outliers`

[English](score_activation_outliers.md) | [中文](score_activation_outliers_ZH.md)

查找超过绝对或相对阈值的大幅值激活。

## 最小用法

data 单窗口输入，捕获指定组件所有有效 token。

**当前限制：** token_offset 是有效 token 列表中的偏移，不一定等于有 padding 布局的物理索引。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/massive_activations/massive_activations.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: scan_massive_activations
  operator: score_activation_outliers
  inputs:
    data: $env.data.redpajama_sequences
  params:
    component: layer.output
    median_multiplier: 1000.0
    max_outliers_per_record_layer: 4096
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `outliers` | `ActivationOutlierTable` | 是；任务分支差异以下文为准 |

outliers 为 ActivationOutlierTable，rows 含 record_id、layer、token_offset、feature、magnitude、baseline、threshold、groups。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"layer.output"` / `"mlp.post_activation"` | 必填 | layer.output 为 block 后 residual；mlp.post_activation 为 MLP 输出投影输入。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 或层号列表。 |
| `relative_baseline` | `"median"` / `"mean"` | `"median"` | median 或 mean：在单条记录/单层全部 token×特征的绝对值上计算。 |
| `relative_multiplier` | number；>0.0 或 null | `null` | 相对基线乘数；与 median_multiplier 不能同时填，两者皆省略有效 1000。 |
| `median_multiplier` | number；>0.0 或 null | `null` | 旧相对乘数名称；只允许 relative_baseline:median。 |
| `absolute_threshold` | number；≥0.0 | `100.0` | 绝对值下限，非负；实际阈值=max(绝对下限,乘数×基线)。 |
| `top_k` | integer；>0 | `3` | 每条记录/层最多保留的前 k 个条目。 |
| `max_outliers_per_record_layer` | integer；>0 | 必填 | 另一个必填条目上限；实际取它与 top_k 较小值。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

取 abs(activation) ≥ threshold 的条目，按幅度降序、展平索引升序返回。

### 方法参考

[*Massive Activations in Large Language Models*](https://arxiv.org/abs/2402.17762)；[`6521c05efd2c22460e8486471c8ef511ebd8c067`](https://github.com/locuslab/massive-activations/commit/6521c05efd2c22460e8486471c8ef511ebd8c067)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/evaluation/score_activation_outliers/operator.py](../../../src/mi/operators/evaluation/score_activation_outliers/operator.py)；[src/mi/operators/evaluation/score_activation_outliers/params.py](../../../src/mi/operators/evaluation/score_activation_outliers/params.py)；[src/mi/operators/evaluation/score_activation_outliers/spec.py](../../../src/mi/operators/evaluation/score_activation_outliers/spec.py)。
