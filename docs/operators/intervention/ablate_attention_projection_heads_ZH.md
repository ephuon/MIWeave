# `ablate_attention_projection_heads`

[English](ablate_attention_projection_heads.md) | [中文](ablate_attention_projection_heads_ZH.md)

在模型副本中消融指定注意力头的投影权重。

## 最小用法

heads 是非空、不重复的 AttentionHeadSet，含 heads:[{layer:0,head:0}]；模型适配器需公开对应投影切片。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/safety_head_attribution/safety_head_attribution.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: ablate_query_heads
  operator: ablate_attention_projection_heads
  inputs:
    heads: $steps.select_sahara_heads.heads
  params:
    projections:
    - q
    mode: scale
    scale_factor: 1.0e-10
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `heads` | `AttentionHeadSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `model` | `ModelHandle` | 是；任务分支差异以下文为准 |

model 是派生 ModelHandle，附 attention_projection_ablation bundle 和来源；后续步骤显式 inputs.model 引用它，默认环境模型不变。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

在独立模型副本上修改权重或训练表示干预，返回派生 `model`；基础模型保留。具体持久行为见下方执行规则。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `projections` | list[`"q"` / `"k"` / `"v"` / `"o"`] | 必填 | q/k/v/o 分别选择 query/key/value/output 投影，可组合且不重复。 |
| `mode` | `"zero"` / `"scale"` / `"head_mean"` | `"zero"` | zero 将选中切片置零；scale 乘 scale_factor；head_mean 用当前克隆模型该投影所有等宽 head block 的均值替换。 |
| `scale_factor` | number | `0.0` | 仅 mode:scale 时参与切片乘法；其他模式不影响权重计算。可为负数或 0，数值须有限。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

先克隆模型，再按适配器清单修改投影切片；重叠/共享切片去重。head_mean 按迭代中的当前参数计算，连续修改多个头时不是一次性冻结所有原始头均值。

### 源码位置

[src/mi/operators/intervention/ablate_attention_projection_heads/operator.py](../../../src/mi/operators/intervention/ablate_attention_projection_heads/operator.py)；[src/mi/operators/intervention/ablate_attention_projection_heads/params.py](../../../src/mi/operators/intervention/ablate_attention_projection_heads/params.py)；[src/mi/operators/intervention/ablate_attention_projection_heads/spec.py](../../../src/mi/operators/intervention/ablate_attention_projection_heads/spec.py)。
