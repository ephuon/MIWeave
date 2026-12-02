# `score_continuations`

[English](score_continuations.md) | [中文](score_continuations_ZH.md)

计算候选接续文本的逐条条件分数和成功标记。

## 最小用法

data 每条含非空 input 和 candidates（名称→接续字符串的对象，或字符串数组）；省略 candidates 时使用 target。接续不为空，需自行包含正确前导空格。

**当前限制：** 当前三个分组参数不会产生文档旧称的分组成功率或调和平均；多 token 比较按平均 NLL，不按序列总概率。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/memit.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: before
  operator: score_continuations
  inputs:
    data: $env.data.evaluation
  params:
    group_by: evaluation_case
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `evaluation` | `ContinuationEvaluation` | 是；任务分支差异以下文为准 |

evaluation 为 ContinuationEvaluation，rows 含每候选 token_ids/token_count/mean_nll/geometric_mean_probability/greedy_match、preferred_success；二候选时另有偏好概率减另一候选的 probability_margin。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `group_by` | string 或 null | `null` | 当前执行不读取；只在输出每行复制所有 groups，不计算分组汇总。 |
| `unit_by` | string 或 null | `null` | 当前执行不读取；不做单位级聚合。 |
| `harmonic_mean_groups` | list[string 或 integer 或 boolean] 或 null | `null` | 当前执行不读取；校验仍要求非空唯一且同时有 group_by，不会输出调和平均。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

对 input+candidate 重新文本编码，要求联合编码保留 input token 前缀；对全部接续 token teacher-force，按最小 mean_nll 选胜者，同分取较早候选。preferred_candidate 可为名称，或 preferred_index 为索引，默认 0。

### 源码位置

[src/mi/operators/evaluation/score_continuations/operator.py](../../../src/mi/operators/evaluation/score_continuations/operator.py)；[src/mi/operators/evaluation/score_continuations/params.py](../../../src/mi/operators/evaluation/score_continuations/params.py)；[src/mi/operators/evaluation/score_continuations/spec.py](../../../src/mi/operators/evaluation/score_continuations/spec.py)。
