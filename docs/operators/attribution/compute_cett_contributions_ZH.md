# `compute_cett_contributions`

[English](compute_cett_contributions.md) | [中文](compute_cett_contributions_ZH.md)

按当前逐 token 实现计算神经元贡献特征；区域聚合尚未执行。

## 最小用法

data 为单输入，模型需能捕获 mlp.post_activation 并公开对应 MLP 输出投影权重。每条输入一个编码窗口。

**当前限制：** 当前区域选择、区域 sum/mean 及 normalizer 名称与执行存在偏差。该输出只能按上述实际公式解释，不能当作完整区域 CETT 复现。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/h_neurons/h_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: compute_cett
  operator: compute_cett_contributions
  inputs:
    data: $env.data.probe_records
  params:
    component: mlp.post_activation
    layers:
    - 0
    - 1
    - 2
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    - 9
    - 10
    - 11
    - 12
    - 13
    - 14
    - 15
    - 16
    - 17
    - 18
    - 19
    - 20
    - 21
    - 22
    - 23
    - 24
    - 25
    - 26
    - 27
    - 28
    - 29
    - 30
    - 31
    - 32
    - 33
    - 34
    - 35
    - 36
    - 37
    - 38
    - 39
    - 40
    - 41
    - 42
    - 43
    - 44
    - 45
    - 46
    - 47
    - 48
    - 49
    - 50
    - 51
    - 52
    - 53
    - 54
    - 55
    - 56
    - 57
    - 58
    - 59
    - 60
    - 61
    - 62
    - 63
    - 64
    - 65
    - 66
    - 67
    - 68
    - 69
    - 70
    - 71
    - 72
    - 73
    - 74
    - 75
    - 76
    - 77
    - 78
    - 79
    regions:
    - name: answer
      span_field: answer_span
    - name: other
      exclude_span_field: answer_span
      complement_scope: all_valid
    aggregation: mean
    epsilon: 1.0e-08
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `features` | `CETTFeatureTable` | 是；任务分支差异以下文为准 |

features 为 CETTFeatureTable；payload 含 component、regions、rows，每行 record_id、layer、token、values、groups。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | 必填 | 固定为 mlp.post_activation。 |
| `layers` | `"all"` 或 list[integer；≥0] | 必填 | all 或从 0 开始的层号列表。 |
| `regions` | 自定义结构（见说明） | 必填 | 必填兼容字段，值会原样写到输出 payload.regions；当前不解析区间、不按它裁剪 token。现有配方使用区域名到区间字段名的对象。 |
| `aggregation` | `"sum"` / `"mean"` | `"sum"` | sum、mean 均可通过参数校验，但当前执行代码不读取该值，不做区域聚合。 |
| `use_absolute_activation` | boolean | `true` | true 对激活取绝对值；false 保留激活符号。 |
| `weight_magnitude` | `"column_l2"` | `"column_l2"` | 仅 column_l2：对输出投影的每个神经元列计算 L2 范数。 |
| `normalizer` | `"down_projection_output_l2"` | `"down_projection_output_l2"` | 声明仅接受 down_projection_output_l2；当前实际分母是贡献向量的绝对值之和，并非投影后输出的 L2 范数。 |
| `epsilon` | number；>0.0 | `1e-12` | 分母下限，避免贡献绝对值和为零。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

对全部有效 token 逐层计算 c=a×列权重L2范数，再输出 c/max(sum(abs(c)),epsilon)。输出仍按 token，未按 regions 或 aggregation 汇总。

### 源码位置

[src/mi/operators/attribution/compute_cett_contributions/operator.py](../../../src/mi/operators/attribution/compute_cett_contributions/operator.py)；[src/mi/operators/attribution/compute_cett_contributions/params.py](../../../src/mi/operators/attribution/compute_cett_contributions/params.py)；[src/mi/operators/attribution/compute_cett_contributions/spec.py](../../../src/mi/operators/attribution/compute_cett_contributions/spec.py)。
