# `score_centroid_contrast`

[English](score_centroid_contrast.md) | [中文](score_centroid_contrast_ZH.md)

比较文本表示到两类质心的相似度并分类。

## 最小用法

centroids 来自同模型的 fit_contrastive_centroid_directions，含请求 layer 的正负质心；data 提供评分输入及所需区间。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: latent_guard
  operator: score_centroid_contrast
  inputs:
    data: $env.data.latent_guard_test
    centroids: $steps.fit_harmfulness.centroids
  params:
    layer: 20
    component: layer.input
    span_field: instruction_span
    token_selector: span_end
    native_token_mean: true
    threshold: 0.0
    positive_label: harmful
    negative_label: harmless
    ground_truth_field: label
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `centroids` | `ContrastiveCentroidDirectionSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `scores` | `CentroidContrastTable` | 是；任务分支差异以下文为准 |

scores 为 CentroidContrastTable，rows 含 positive_cosine、negative_cosine、contrast、prediction、ground_truth。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layer` | integer；≥0 | 必填 | 从 0 开始的目标层号，必须存在于 centroids.directions。 |
| `component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 为 block 前，layer.output 为 block 后；应与拟合时保持一致。 |
| `span_field` | string | 必填 | 默认评分区间名称，也用于 token_selector:span_end。 |
| `token_selector` | 自定义结构（见说明） | 必填 | 必填但可 null；null 取 span_field 整段，span_end 取区间末尾，其他见下方选择说明。 |
| `native_token_mean` | boolean | `false` | true 在捕获精度中先平均 token；false 先转 CPU float32。应与质心拟合保持一致。 |
| `threshold` | number | 必填 | cos(当前向量,正质心)−cos(当前向量,负质心) 的分类阈值。 |
| `positive_label` | string 或 integer 或 boolean | 必填 | contrast ≥ threshold 时输出的标签。 |
| `negative_label` | string 或 integer 或 boolean | 必填 | contrast < threshold 时输出的标签。 |
| `ground_truth_field` | string 或 null | `null` | 可选记录顶层真值字段，只复制到结果，不计算准确率。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

每条记录对所选 token 平均后，以 float64 计算两种余弦及差值。

`tokens`/`token_selector` 使用本算子明确支持的选择方式：

| 填法 | 实际选择 |
|---|---|
| `{mode: last}` 或 `{mode: last_valid}` | 该输入最后一个 mask=1 的 token |
| `{mode: all_valid}` 或 `{mode: mean_valid}` | 全部有效 token；本算子随后按其算法做 token 归约 |
| `{mode: offset_from_end, offset: -2}` | 有效 token 倒数第 2 个；offset 必须为负整数，-1 是最后一个 |
| `{mode: span, field: answer_span}` | 数据命名区间内的全部有效 token |
| `{mode: span_end, field: answer_span}` | 该命名区间的最后一个有效位置 |

span/span_end 的 `field` 也接受 `span_field`；选择一种写法。字符串 `last`、
`last_valid`、`all_valid` 以及实际命名区间的字段名也可使用。每条输入只接受一个
编码窗口；paired 数据的两侧分别解析。区间及预分词坐标规则见
[数据与 token 区间](../../execution_ZH.md#数据与-token-区间)。这些写法不适用于所有
同名 token 参数，其他算子以各自的选择说明为准。

### 源码位置

[src/mi/operators/evaluation/score_centroid_contrast/operator.py](../../../src/mi/operators/evaluation/score_centroid_contrast/operator.py)；[src/mi/operators/evaluation/score_centroid_contrast/params.py](../../../src/mi/operators/evaluation/score_centroid_contrast/params.py)；[src/mi/operators/evaluation/score_centroid_contrast/spec.py](../../../src/mi/operators/evaluation/score_centroid_contrast/spec.py)。
