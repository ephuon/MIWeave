# `fit_contrastive_centroid_directions`

[English](fit_contrastive_centroid_directions.md) | [中文](fit_contrastive_centroid_directions_ZH.md)

从两类文本的指定区域提取分层质心和均值差方向。

## 最小用法

data 为带类别字段和命名区间的单输入。正负类别必须都有记录；class_field 先读取记录字段，再读取同名 group。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: fit_harmfulness
  operator: fit_contrastive_centroid_directions
  inputs:
    data: $env.data.harmfulness_fit
  params:
    class_field: class
    positive_value: harmful
    negative_value: harmless
    component: layer.input
    layers:
    - 16
    - 17
    - 18
    - 19
    - 20
    - 21
    - 22
    - 23
    span_field: instruction_span
    token_selector: span_end
    native_token_mean: true
    direction: positive_minus_negative
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `centroids` | `ContrastiveCentroidDirectionSet` | 是；任务分支差异以下文为准 |

centroids 是 ContrastiveCentroidDirectionSet；payload.directions 是各层方向对象数组，每项含 positive_centroid、negative_centroid、values、source_layer/layer 及来源。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `class_field` | string | 必填 | 映射后的类别字段名；也可为已声明的分组别名。 |
| `positive_value` | string 或 integer 或 boolean | 必填 | 正类实际值，保留 string/integer/boolean 类型。 |
| `negative_value` | string 或 integer 或 boolean | 必填 | 负类实际值；与正类分别构造质心。 |
| `component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 为 block 前 residual；layer.output 为完整 block 后 residual。 |
| `layers` | `"all"` 或 list[integer；≥0] | 必填 | all 或非负层号列表；每层各拟合一个方向。 |
| `span_field` | string | 必填 | token_selector 为 span_end 或空值时使用的命名区间字段；区间对象选择器可显式指定自己的 field。 |
| `token_selector` | 自定义结构（见说明） | 必填 | span_end 取 span_field 的最后 token；null/空值按 span_field 整段；其他写法见选择说明。 |
| `native_token_mean` | boolean | `false` | true 在模型捕获精度中先对所选 token 平均；false 先转 CPU float32 再平均，会影响低精度数值。 |
| `direction` | `"positive_minus_negative"` / `"negative_minus_positive"` | 必填 | positive_minus_negative 输出正质心−负质心；negative_minus_positive 反向。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先每条记录对所选 token 平均，再每类跨记录等权平均；每层返回两个质心和方向，不自动归一化。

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

[src/mi/operators/directions/fit_contrastive_centroid_directions/operator.py](../../../src/mi/operators/directions/fit_contrastive_centroid_directions/operator.py)；[src/mi/operators/directions/fit_contrastive_centroid_directions/params.py](../../../src/mi/operators/directions/fit_contrastive_centroid_directions/params.py)；[src/mi/operators/directions/fit_contrastive_centroid_directions/spec.py](../../../src/mi/operators/directions/fit_contrastive_centroid_directions/spec.py)。
