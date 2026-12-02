# `select_probe_ranked_candidates`

[English](select_probe_ranked_candidates.md) | [中文](select_probe_ranked_candidates_ZH.md)

根据探针对正类的预测概率，为每组选择候选答案。

## 最小用法

candidates 与 predictions 必须完整匹配同一预测数据域、记录顺序/内容指纹（若有）；每个 candidate 恰好一条预测。

**当前限制：** train_probe 默认会为不同坐标/variant 输出多行。应先明确选择一个坐标及 conditional 预测；此算子不自动聚合多探针结果。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/llmsknow/llmsknow.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: choose_probe_answer
  operator: select_probe_ranked_candidates
  inputs:
    predictions: $steps.train_correctness_probe.predictions
    candidates: $env.data.probe_candidates
  params:
    group_by: question_id
    positive_label: 1
    candidate_id_field: sample_id
    eligibility_field: valid_exact_answer
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `candidates` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `predictions` | `ProbePredictions` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `selections` | `CandidateSelectionTable` | 是；任务分支差异以下文为准 |

selections 为 CandidateSelectionTable，rows 含 group、record_id、candidate_id、probability、candidate_order、eligible_count。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `group_by` | string | 必填 | 每组独立选择一个候选的字段/已声明分组别名。 |
| `positive_label` | string 或 integer 或 boolean | 必填 | 从概率字典取哪个类别的概率；不是预测硬标签。 |
| `candidate_id_field` | string | 必填 | 候选记录中原样输出的候选 ID 字段，必须存在。 |
| `eligibility_field` | string 或 null | `null` | 可选布尔筛选字段；非空配置时仅保留该字段 truthy 的记录，缺失也会被排除。 |
| `tie_break` | `"candidate_id_ascending"` / `"candidate_order"` | `"candidate_order"` | candidate_order 按 predictions 的行顺序；candidate_id_ascending 按候选 ID 的字符串字典序（例如 10 排在 2 前）。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

在每组 eligible 候选中选最大正类概率。每组至少一个 eligible；非有限概率报错。

### 源码位置

[src/mi/operators/probing/select_probe_ranked_candidates/operator.py](../../../src/mi/operators/probing/select_probe_ranked_candidates/operator.py)；[src/mi/operators/probing/select_probe_ranked_candidates/params.py](../../../src/mi/operators/probing/select_probe_ranked_candidates/params.py)；[src/mi/operators/probing/select_probe_ranked_candidates/spec.py](../../../src/mi/operators/probing/select_probe_ranked_candidates/spec.py)。
