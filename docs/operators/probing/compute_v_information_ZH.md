# `compute_v_information`

[English](compute_v_information.md) | [中文](compute_v_information_ZH.md)

比较条件探针和 zero-input 对照的测试预测，计算 V-information。

## 最小用法

predictions 必须包含 train_probe 的 conditional 和 zero_input 两种测试预测，且每个 task/component/layer/token_slot 的记录 ID 和 true_label 一一对应。

**当前限制：** 不能直接消费 select_sparse_probe_units 的预测：它没有这两个 variant 及对应真类对数概率。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../examples/quickstart/experiment.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: information
  operator: compute_v_information
  inputs:
    predictions: $steps.probe.predictions
  params:
    probability_offset: 0.01
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `predictions` | `ProbePredictions` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `metrics` | `MetricTable` | 是；任务分支差异以下文为准 |

metrics 为 MetricTable，rows 含 sample_count、两种 entropy/accuracy、v_information；顶层 v_information 是按样本数加权的兼容均值。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `log_base` | number；>0.0 | `2.0` | 正数且不等于 1；2 用 bit，数学常数 e 用 nat。0–1 的底数虽能通过校验但会改变常用信息量符号。 |
| `probability_offset` | number；≥0.0；<1.0 或 null | `null` | 对概率直接加的平滑项 [0,1)；省略有效 0，不重新归一化。 |
| `epsilon` | number；≥0.0；<1.0 或 null | `null` | probability_offset 的兼容名称；同时填写必须相同。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

分别对测试记录平均 −log_base(p_true+offset)，返回 null_entropy−conditional_entropy。offset=0 使用已存的 true_label_log_probability，避免概率下溢。

### 源码位置

[src/mi/operators/probing/compute_v_information/operator.py](../../../src/mi/operators/probing/compute_v_information/operator.py)；[src/mi/operators/probing/compute_v_information/params.py](../../../src/mi/operators/probing/compute_v_information/params.py)；[src/mi/operators/probing/compute_v_information/spec.py](../../../src/mi/operators/probing/compute_v_information/spec.py)。
