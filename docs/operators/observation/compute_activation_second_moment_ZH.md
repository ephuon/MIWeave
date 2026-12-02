# `compute_activation_second_moment`

[English](compute_activation_second_moment.md) | [中文](compute_activation_second_moment_ZH.md)

计算 MLP key 激活的未中心化二阶矩，供知识编辑使用。

## 最小用法

data 普通 input，或保留 input 与顶层 input_ids 的预分词数据；每条一个窗口，不直接接受 paired。

**当前限制：** 实现会暂存激活，sample_size 不是内存流式上限。要跨层使用同一随机样本，预先准备固定子集并用 sample_size:null。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/memit/memit_mass_edit.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: moment_l3
  operator: compute_activation_second_moment
  inputs:
    data: $env.data.statistics_corpus
  params:
    component: mlp.post_activation
    layer: 3
    sample_size: 100000
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `moment` | `ActivationSecondMoment` | 是；任务分支差异以下文为准 |

moment 为 ActivationSecondMoment；payload.matrix 是二维数组，另含 layer、component、token_count、base_model/model_fingerprint。不含 record_count。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | 必填 | 固定为 mlp.post_activation，即 MLP 输出投影的 key 输入。 |
| `layer` | integer；≥0 | 必填 | 从 0 开始的单个 block 层号。 |
| `sample_size` | integer；>0 或 null | `null` | null 使用全部记录；正整数限制记录数，不是 token 数。大于数据量时当前代码使用全部记录。 |
| `sample_mode` | `"random"` / `"first"` | `"random"` | random 使用含 step ID 的确定性种子抽记录；first 取文件前 sample_size 条；只有实际截取记录时才有差异。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

拼接所选记录全部有效 token 的激活 X，以 float32 计算未中心化二阶矩 XᵀX/N。单机多卡部分和使用 float64 累积后合并。

### 源码位置

[src/mi/operators/observation/compute_activation_second_moment/operator.py](../../../src/mi/operators/observation/compute_activation_second_moment/operator.py)；[src/mi/operators/observation/compute_activation_second_moment/params.py](../../../src/mi/operators/observation/compute_activation_second_moment/params.py)；[src/mi/operators/observation/compute_activation_second_moment/spec.py](../../../src/mi/operators/observation/compute_activation_second_moment/spec.py)。
