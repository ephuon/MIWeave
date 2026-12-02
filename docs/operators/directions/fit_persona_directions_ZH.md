# `fit_persona_directions`

[English](fit_persona_directions.md) | [中文](fit_persona_directions_ZH.md)

比较成对人格回答的区域激活，提取多层人格方向。

## 最小用法

data 使用 paired；每侧声明自己的回答区间。记录的分组不会自动过滤：只把需要参与拟合的记录放进该数据源。

**当前限制：** 若只希望拟合 eligible=true 或某个 trait，先明确生成相应数据文件；仅在 groups 中声明字段不会筛选输入。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/persona_vectors/persona_vectors.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: fit_evil_directions
  operator: fit_persona_directions
  inputs:
    data: $env.data.extraction_pairs
  params:
    positive_member: positive
    negative_member: negative
    positive_response_span_field: positive_response_span
    negative_response_span_field: negative_response_span
    component: layer.output
    layers:
    - 15
    - 16
    - 17
    - 18
    - 19
    - 20
    - 21
    - 22
    normalization: none
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `directions` | `ResidualDirectionSet` | 是；任务分支差异以下文为准 |

directions 是 ResidualDirectionSet；payload.directions 为各层 ResidualDirection 数组，含 values、source_layer 及兼容 layer 字段。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `positive_member` | string | 必填 | paired 数据中正侧的成员别名，对应 fields 映射后的字段名。 |
| `negative_member` | string | 必填 | paired 数据中负侧的成员别名；方向的正负号取决于正侧减负侧。 |
| `positive_response_span_field` | string | 必填 | 正侧回答的命名 token 区间字段。 |
| `negative_response_span_field` | string | 必填 | 负侧回答的命名 token 区间字段，可与正侧不同。 |
| `component` | `"layer.output"` | 必填 | 固定为 layer.output，即完整 block 后 residual。 |
| `layers` | `"all"` 或 list[integer；≥0] | 必填 | all 或非负层号列表；每层生成一条方向。 |
| `token_reduction` | `"mean_span"` | `"mean_span"` | 固定 mean_span：每个回答区间内的 token 等权平均。 |
| `record_reduction` | `"difference_of_means"` | `"difference_of_means"` | 固定 difference_of_means：正侧记录均值减负侧记录均值，每条记录等权。 |
| `normalization` | `"none"` / `"l2"` | `"l2"` | none 保留实际差值的长度；l2 将差值除以其 L2 范数，得到单位方向。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐层对正/负回答表示取均值差；可选 L2 归一化。不按 trait/eligible 分组分别拟合或自动筛除记录。

### 源码位置

[src/mi/operators/directions/fit_persona_directions/operator.py](../../../src/mi/operators/directions/fit_persona_directions/operator.py)；[src/mi/operators/directions/fit_persona_directions/params.py](../../../src/mi/operators/directions/fit_persona_directions/params.py)；[src/mi/operators/directions/fit_persona_directions/spec.py](../../../src/mi/operators/directions/fit_persona_directions/spec.py)。
