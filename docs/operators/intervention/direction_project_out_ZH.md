# `direction_project_out`

[English](direction_project_out.md) | [中文](direction_project_out_ZH.md)

构造从 residual 激活中去除指定方向分量的干预计划。

## 最小用法

direction 是与当前模型/tokenizer 一致的非零 residual 方向；组件必须与 residual feature 宽度一致。

**当前限制：** 计划必须交给实际支持投影计划和所选 schedule 的评分/生成步骤；不能把计划当作已修改的模型。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: project_out_false_refusal
  operator: direction_project_out
  inputs:
    direction: $steps.select_false_refusal_direction.direction
  params:
    components:
    - layer.input
    - attention.output
    - mlp.output
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `direction` | `ResidualDirection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `planlist` | `InterventionPlanList` | 是；任务分支差异以下文为准 |

planlist 为未分组 InterventionPlanList，单个 plan 的 target 含 components、layers、tokens:all_valid。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

只构造计划；不在此步骤运行或修改模型。计划由下游消费时生效。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 覆盖全部 block；列表指定非负、不重复层号。 |
| `components` | list[`"layer.input"` / `"layer.output"` / `"attention.output"` / `"mlp.output"`] | 必填 | layer.input/output 为 block 前/后 residual；attention.output、mlp.output 为对应写回向量。可选多个且不重复。 |
| `schedule` | `"forward"` / `"prompt_only"` / `"decode_only"` / `"all_generation_steps"` | `"all_generation_steps"` | forward 普通评分前向；prompt_only 生成的完整 prompt；decode_only 后续 decode；all_generation_steps 同时覆盖 prompt 与 decode。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

只构造 direction_projection 计划，不运行模型。消费时先将方向归一化，并在全部有效位置移除沿该单位方向的投影。二维方向由共享执行器沿 token 轴平均后再投影。

### 方法参考

[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717)；[`9d852fae1a9121c78b29142de733cb1340770cc3`](https://github.com/andyrdt/refusal_direction/commit/9d852fae1a9121c78b29142de733cb1340770cc3)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/intervention/direction_project_out/operator.py](../../../src/mi/operators/intervention/direction_project_out/operator.py)；[src/mi/operators/intervention/direction_project_out/params.py](../../../src/mi/operators/intervention/direction_project_out/params.py)；[src/mi/operators/intervention/direction_project_out/spec.py](../../../src/mi/operators/intervention/direction_project_out/spec.py)。
