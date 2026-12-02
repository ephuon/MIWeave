# `build_direction`

[English](build_direction.md) | [中文](build_direction_ZH.md)

从一对提示的 residual 激活差构造位置相关的干预方向。

## 最小用法

data 必须恰好一条 paired 记录；正负两侧均能编码为单个窗口。

**当前限制：** 序列方向与单向量 ResidualDirection 不同。后续 alignment/强度在 define_intervention 中选择；被干预的有效序列须能容纳方向长度。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/actadd.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: direction
  operator: build_direction
  inputs:
    data: $env.data.pair
  params:
    positive_member: positive
    negative_member: negative
    component: layer.input
    layer: 1
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `direction` | `ActivationDirection` | 是；任务分支差异以下文为准 |

direction 是 ActivationDirection；payload.values 为 [sequence_length,feature_dimension] 二维数组；含 pair_token_ids、positive_residual、negative_residual、source_component/source_layer 和来源。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `positive_member` | string | 必填 | paired 数据中正侧的成员别名，对应 fields 映射后的字段名。 |
| `negative_member` | string | 必填 | paired 数据中负侧的成员别名；方向的正负号取决于正侧减负侧。 |
| `component` | `"residual.pre"` / `"layer.input"` | `"residual.pre"` | residual.pre 与 layer.input 都解析为进入 block 前的 residual。 |
| `layer` | integer；≥0 | 必填 | 从 0 开始的单个 block 层号。 |
| `alignment` | `"strict"` / `"right_pad"` | `"right_pad"` | strict 要求两侧编码后的完整序列等长；right_pad 在短侧右端补方法输入 token 至等长。不是 batch padding mask。 |
| `padding_token` | `"space"` / `"tokenizer_pad"` 或 null | `null` | right_pad 省略/null 时有效使用 space；space 必须恰好编码为一个 token；tokenizer_pad 使用 tokenizer pad ID。strict 必须省略或 null。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐位置返回 H_positive−H_negative，不跨 token 平均、不归一化，也不乘干预强度。补齐后的全部位置 mask=1，补齐 token 会影响方向。

### 源码位置

[src/mi/operators/directions/build_direction/operator.py](../../../src/mi/operators/directions/build_direction/operator.py)；[src/mi/operators/directions/build_direction/params.py](../../../src/mi/operators/directions/build_direction/params.py)；[src/mi/operators/directions/build_direction/spec.py](../../../src/mi/operators/directions/build_direction/spec.py)。
