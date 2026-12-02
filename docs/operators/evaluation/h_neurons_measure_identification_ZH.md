# `h_neurons.measure_identification`

[English](h_neurons_measure_identification.md) | [中文](h_neurons_measure_identification_ZH.md)

按固定 H-Neurons 协议识别与编造回答相关的神经元。

## 最小用法

这是专用 H-Neurons 流程。data 每条含 input_ids、answer_span:[start,end)、question_id、split、probe_class（hallucinated/faithful）；回答区间及其补集都非空。protocol 需匹配模型和层清单。

**当前限制：** 不接受任意只提供公共坐标的模型。协议 schema_version 必须 h-neurons-genuine-reduced-protocol/v1；训练需两类记录。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/h_neurons/h_neurons_repository_variant.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: identify_h_neurons
  operator: h_neurons.measure_identification
  inputs:
    data: $env.data.records
    protocol: $env.assets.protocol
    model: $env.model
  params:
    model_source: meta-llama/Meta-Llama-3.1-8B-Instruct
    model_revision: 0e9e39f249a16976918f6564b8830bc894c89659
    expected_record_count: 20
    layers:
    - 0
    - 1
    - 2
    - 3
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `protocol` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `report` | `HNeuronIdentificationReport` | 是；任务分支差异以下文为准 |

report 为 HNeuronIdentificationReport，含 features、training_rows、coefficients、intercept、selection（flat_index/layer/unit）、predictions、cleanup；不是可直接消费的 NeuronSelection。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

训练探针或分类器，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `model_source` | string | 必填 | protocol.model.source 对应的模型来源字符串。 |
| `model_revision` | string | 必填 | 模型实际 revision，须与 protocol.model.revision 相同。 |
| `expected_record_count` | integer；>0 | 必填 | 要求 data 的精确记录数；ID 不能重复。 |
| `layers` | `"all"` 或 list[integer；≥0] | 必填 | 请显式填层号数组并与 protocol.layers 完全一致；虽然声明允许 all，当前代码直接遍历该值转整数，all 无法运行。 |
| `epsilon` | number；>0.0 | `1e-08` | CETT 分母的正平滑：\|\|down_proj输出\|\|₂+epsilon。 |
| `regularization_c` | number；>0.0 | `1.0` | L1 liblinear 逻辑回归的 C，越小正则化越强。 |
| `max_iterations` | integer；>0 | `1000` | 逻辑回归最大迭代次数。 |
| `random_state` | integer | `42` | sklearn 独立随机种子，直接用该值，不从 runtime seed 派生。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

要求 model.model.layers 且每块有 mlp.down_proj。捕获输出投影输入 a，计算 |a_j|×||W[:,j]||₂/(||输出||₂+epsilon)，分别平均回答/补集。拼接所选层训练 L1 探针，选择正系数单元；test 只预测回答表示。

### 源码位置

[src/mi/operators/evaluation/h_neurons/operator.py](../../../src/mi/operators/evaluation/h_neurons/operator.py)；[src/mi/operators/evaluation/h_neurons/params.py](../../../src/mi/operators/evaluation/h_neurons/params.py)；[src/mi/operators/evaluation/h_neurons/spec.py](../../../src/mi/operators/evaluation/h_neurons/spec.py)。
