# `knowledge_neurons.refine`

[English](knowledge_neurons_refine.md) | [中文](knowledge_neurons_refine_ZH.md)

聚合同一事实的多条提示，筛选事实和关系共享的知识神经元。

## 最小用法

selection 是逐记录选择：group_dimensions 包含 fact_group/relation_group，records 含 group_values 和 layers。同一事实只能属于一个 relation。

**当前限制：** 这是知识神经元方法的覆盖率细化，不是任意 records 选择的通用无损转换。输出多组计划在通用执行器中不会自动分组独立运行。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/knowledge_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: refine
  operator: knowledge_neurons.refine
  inputs:
    selections: $steps.select.selection
  params:
    fact_group: fact_id
    relation_group: relation
    initial_share: 0.5
    share_step: 0.1
    target_mean_min: 0
    target_mean_max: 100
    max_iterations: 2
    min_prompt_occurrences: 1
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `selections` | `Selection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `relation_selection` | `Selection` | 是；任务分支差异以下文为准 |
| `report` | `Report` | 是；任务分支差异以下文为准 |
| `selection` | `Selection` | 是；任务分支差异以下文为准 |

selection 为按事实 groups→layers 的 Selection；relation_selection 为按关系 groups→layers 的 Selection；report 含每个关系的 final_share、mean_neuron_count、iterations、converged。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `fact_group` | string | 必填 | 事实分组别名；同一事实的多种 prompt 用于求共享神经元。 |
| `relation_group` | string | 必填 | 关系分组别名；必须不同于 fact_group，每个事实只属于一个关系。 |
| `initial_share` | number；>0.0；≤1.0 | `0.7` | 初始事实内 prompt 覆盖比例，范围 (0,1]。 |
| `share_step` | number；>0.0；<1.0 | `0.05` | 每次迭代调整覆盖比例的步长，范围 (0,1)。 |
| `target_mean_min` | number；≥0.0 | `2.0` | 每个关系内各事实神经元数均值的期望下限，含边界。 |
| `target_mean_max` | number；≥0.0 | `5.0` | 上述均值的期望上限，须不小于下限。 |
| `max_iterations` | integer；>0 | `6` | 每个关系最多调整次数；达到次数仍可返回 converged:false。 |
| `min_prompt_occurrences` | integer；>0 | `3` | 一个单元至少出现在多少条该事实的 prompt 中；与 share×prompt数同时作为下限。 |
| `relation_share` | number；>0.0；≤1.0 | `0.1` | 关系级选择要求单元至少出现在此比例的事实中，范围 (0,1]。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐关系迭代：每个事实保留出现次数 ≥ max(prompt数×share,min_prompt_occurrences) 的坐标。均值低于下限则减少 share，高于上限则增加；share 越界时报错。随后按事实覆盖比例汇总关系选择。

### 源码位置

[src/mi/operators/selection/knowledge_neurons_refine/operator.py](../../../src/mi/operators/selection/knowledge_neurons_refine/operator.py)；[src/mi/operators/selection/knowledge_neurons_refine/params.py](../../../src/mi/operators/selection/knowledge_neurons_refine/params.py)；[src/mi/operators/selection/knowledge_neurons_refine/spec.py](../../../src/mi/operators/selection/knowledge_neurons_refine/spec.py)。
