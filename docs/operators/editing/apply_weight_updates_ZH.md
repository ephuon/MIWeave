# `apply_weight_updates`

[English](apply_weight_updates.md) | [中文](apply_weight_updates_ZH.md)

把权重增量应用到独立模型副本，得到编辑后模型。

## 最小用法

updates 为 WeightUpdateSet，base_model/base_model_fingerprint 必须等于输入 model 指纹；支持 updates/items 数组，每项 parameter、delta，可选 shape。

**当前限制：** delta 可为数值数组或 tensor sidecar，后者需保留实际文件。不能将已编辑模型再次接收要求原始 base 指纹的同一增量。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/memit.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: apply
  operator: apply_weight_updates
  inputs:
    updates: $steps.updates.updates
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `updates` | `WeightUpdateSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `model` | `ModelHandle` | 是；任务分支差异以下文为准 |

model 为新的 ModelHandle，可通过 $steps.<id>.model 传给后续评分/生成；该输出不缓存。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

在独立模型副本上修改权重或训练表示干预，返回派生 `model`；基础模型保留。具体持久行为见下方执行规则。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

无算子参数；`params` 省略或填 `{}`。输入产物本身的字段仍须满足上文约束。

## 高级用法（一般情况不需要）

### 执行规则与组合约束

无算子参数。在基础模型深拷贝上校验全部目标坐标、delta 形状/有限值后加上所有增量。公共参数坐标会转换为后端存储布局；旧字符串参数名直接按存储布局处理。

### 源码位置

[src/mi/operators/editing/apply_weight_updates/operator.py](../../../src/mi/operators/editing/apply_weight_updates/operator.py)；[src/mi/operators/shared/params.py](../../../src/mi/operators/shared/params.py)；[src/mi/operators/editing/apply_weight_updates/spec.py](../../../src/mi/operators/editing/apply_weight_updates/spec.py)。
