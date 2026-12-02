# `build_contrastive_mean_direction`

[English](build_contrastive_mean_direction.md) | [中文](build_contrastive_mean_direction_ZH.md)

对成对文本或预分词输入的激活差取均值，提取行为方向。

## 最小用法

data 使用 paired；每侧可以是文本、整数 IDs 或含 input_ids/mask 的对象，不能与记录顶层 IDs/mask 混用。

**当前限制：** 零差值在 normalization:none/l2 两种模式下都会被方向产物校验拒绝，不能产生有效方向。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/caa/caa.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: build_sycophancy_caa
  operator: build_contrastive_mean_direction
  inputs:
    data: $env.data.sycophancy_pairs
  params:
    positive_member: matching_behavior
    negative_member: not_matching_behavior
    component: layer.output
    layer: 13
    tokens:
      mode: offset_from_end
      offset: -2
    normalization: none
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `direction` | `ResidualDirection` | 是；任务分支差异以下文为准 |

direction 是 ResidualDirection；payload.values 是一维 JSON 浮点数组，另含 source_component、source_layer、feature_dimension、model/tokenizer 指纹及 provenance。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `positive_member` | string | 必填 | paired 数据中正侧的成员别名，对应 fields 映射后的字段名。 |
| `negative_member` | string | 必填 | paired 数据中负侧的成员别名；方向的正负号取决于正侧减负侧。 |
| `component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 为 block 前 residual；layer.output 为完整 block 后 residual。 |
| `layer` | integer；≥0 | 必填 | 从 0 开始的单个 block 层号。 |
| `tokens` | 自定义结构（见说明） | 必填 | 选择各侧的 token；完整写法见下方选择说明。 |
| `aggregation` | `"mean_paired_difference"` | `"mean_paired_difference"` | 固定为 mean_paired_difference：先每侧对所选 token 平均，再对记录等权取正侧减负侧的均值。 |
| `normalization` | `"none"` / `"l2"` | `"l2"` | none 保留实际差值的长度；l2 将差值除以其 L2 范数，得到单位方向。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

每条记录分别计算正/负侧所选激活均值，再跨记录取均值差。选择多个 token 不要求两侧区间长度相同。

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

### 方法参考

[*Steering Llama 2 via Contrastive Activation Addition*](https://arxiv.org/abs/2312.06681)；[`5dabbbd9a0bca5f25e174501e959de378806aa48`](https://github.com/nrimsky/CAA/commit/5dabbbd9a0bca5f25e174501e959de378806aa48)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/directions/build_contrastive_mean_direction/operator.py](../../../src/mi/operators/directions/build_contrastive_mean_direction/operator.py)；[src/mi/operators/directions/build_contrastive_mean_direction/params.py](../../../src/mi/operators/directions/build_contrastive_mean_direction/params.py)；[src/mi/operators/directions/build_contrastive_mean_direction/spec.py](../../../src/mi/operators/directions/build_contrastive_mean_direction/spec.py)。
