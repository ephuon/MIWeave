# `score_attention_outliers`

[English](score_attention_outliers.md) | [中文](score_attention_outliers_ZH.md)

对已捕获的注意力概率分析异常受关注的 key 位置。

## 最小用法

maps 必须是未 head_reduction 的 probabilities（[head,query,key]，query/key 方阵），非负有限，每行和约为 1；保留 source_dtype 可调整低精度容忍。

**当前限制：** baseline=0 时 ratio 当前为 Infinity；mean_multiplier 名称不会强制使用 mean，仍取决于 key_baseline。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/systematic_outliers/systematic_outliers.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: score_attention_keys_paper
  operator: score_attention_outliers
  inputs:
    maps: $steps.capture_attention_probabilities.maps
  params:
    query_reduction: sum
    head_aggregation: mean_before_scoring
    threshold_rule: mean_multiplier
    key_baseline: mean
    comparison: gt
    top_k_keys: 2
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `maps` | `AttentionMapSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `outliers` | `AttentionOutlierTable` | 是；任务分支差异以下文为准 |

outliers 为 AttentionOutlierTable，rows 含 record_id、layer、head（或 aggregate）、key_index、score、baseline、ratio、threshold。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `query_reduction` | `"max"` / `"mean"` / `"sum"` | 必填 | max/mean/sum 分别沿 query 轴对每个 key 取最大/平均/总量。 |
| `head_aggregation` | `"none"` / `"mean"` / `"max"` / `"mean_before_scoring"` | 必填 | none 各 head 独立；mean/max 先 query 归约再跨 head 平均/最大；mean_before_scoring 先平均注意力矩阵，再做 query 归约。 |
| `threshold_rule` | `"baseline_multiplier"` / `"mean_multiplier"` / `"sequence_fraction"` | 必填 | baseline_multiplier 与 mean_multiplier 当前等价，均用所选 key_baseline×threshold_multiplier；sequence_fraction 用 sequence_fraction×key数。 |
| `key_baseline` | `"mean"` / `"median"` | 必填 | 在每个最终 key 分数向量上取 mean 或 median。 |
| `threshold_multiplier` | number；>0.0 | `1000.0` | 基线倍数阈值的正乘数。 |
| `sequence_fraction` | number；≥0.0；≤1.0 | `0.0` | sequence_fraction 规则的 [0,1] 系数；实际乘 key 数，不是概率分位数。 |
| `comparison` | `"gt"` / `"ge"` | 必填 | gt 严格大于；ge 大于等于。 |
| `top_k_keys` | integer；>0 | 必填 | 每个最终 head/aggregate 最多返回的高分 key 数，同分 key 索引升序。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先按指定次序归约，再计算基线、阈值，筛选与排序。

### 源码位置

[src/mi/operators/evaluation/score_attention_outliers/operator.py](../../../src/mi/operators/evaluation/score_attention_outliers/operator.py)；[src/mi/operators/evaluation/score_attention_outliers/params.py](../../../src/mi/operators/evaluation/score_attention_outliers/params.py)；[src/mi/operators/evaluation/score_attention_outliers/spec.py](../../../src/mi/operators/evaluation/score_attention_outliers/spec.py)。
