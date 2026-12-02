# `orthogonalize_residual_writers`

[English](orthogonalize_residual_writers.md) | [中文](orthogonalize_residual_writers_ZH.md)

在模型副本中去除 residual 写入权重沿指定方向的分量。

## 最小用法

direction 为同模型、同 tokenizer 的非零 residual 方向；模型适配器必须提供完整 residual writer 清单。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/refusal_direction/refusal_direction.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: orthogonalize_refusal_direction
  operator: orthogonalize_residual_writers
  inputs:
    direction: $steps.select_refusal_direction.direction
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `direction` | `ResidualDirection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `model` | `ModelHandle` | 是；任务分支差异以下文为准 |

model 是派生 ModelHandle，来源包含实际修改的 writer 名称和输出轴；基础模型不变。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

在独立模型副本上修改权重或训练表示干预，返回派生 `model`；基础模型保留。具体持久行为见下方执行规则。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

无算子参数；`params` 省略或填 `{}`。输入产物本身的字段仍须满足上文约束。

## 高级用法（一般情况不需要）

### 执行规则与组合约束

无算子参数。在克隆模型上，逐 writer 沿 residual 输出轴移除方向投影，CPU float64 计算后转回参数精度。清单缺失或维度不一致时报错，不退化为只改部分 writer。

### 方法参考

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)；[`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/intervention/orthogonalize_residual_writers/operator.py](../../../src/mi/operators/intervention/orthogonalize_residual_writers/operator.py)；[src/mi/operators/shared/params.py](../../../src/mi/operators/shared/params.py)；[src/mi/operators/intervention/orthogonalize_residual_writers/spec.py](../../../src/mi/operators/intervention/orthogonalize_residual_writers/spec.py)。
