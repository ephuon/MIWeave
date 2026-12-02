# `compare_direction_geometry`

[English](compare_direction_geometry.md) | [中文](compare_direction_geometry_ZH.md)

比较指定层方向的夹角、投影和正交残差。

## 最小用法

left/right 均为 directions 数组的方向集合，元素含 layer、values；请求层存在，向量等维、有限、非零；双方已有模型指纹须一致。

**当前限制：** l2_distance 当前比较单位向量，原始方向模长不同不会增加此距离。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: compare_directions
  operator: compare_direction_geometry
  inputs:
    left: $steps.fit_harmfulness.centroids
    right: $steps.fit_refusal.centroids
  params:
    layer_pairs:
    - - 20
      - 20
    measures:
    - cosine
    - absolute_cosine
    - left_on_right
    - right_on_left
    - orthogonal_residual_fraction
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `left` | `ContrastiveCentroidDirectionSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `right` | `ContrastiveCentroidDirectionSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `geometry` | `DirectionGeometryTable` | 是；任务分支差异以下文为准 |

geometry 为 DirectionGeometryTable，每行 left_layer、right_layer、请求指标和来源指纹。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layer_pairs` | list[list[integer；≥0]] | 必填 | 非空且不重复的 [左层号,右层号] 二元数组，例如 [[0,0],[1,2]]。 |
| `measures` | list[`"cosine"` / `"absolute_cosine"` / `"angle_degrees"` / `"l2_distance"` / `"left_on_right"` / `"right_on_left"` / `"orthogonal_residual_fraction"`] | 必填 | cosine 有符号夹角余弦；absolute_cosine 其绝对值；angle_degrees=acos(cosine) 的度数；l2_distance 是两个单位向量距离；left_on_right=(a·b)/\|\|b\|\|²；right_on_left=(a·b)/\|\|a\|\|²；orthogonal_residual_fraction=sqrt(1−cos²)。非空且不重复。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐个指定层对计算请求的几何量，不自动对齐不同模型坐标系。

### 源码位置

[src/mi/operators/evaluation/compare_direction_geometry/operator.py](../../../src/mi/operators/evaluation/compare_direction_geometry/operator.py)；[src/mi/operators/evaluation/compare_direction_geometry/params.py](../../../src/mi/operators/evaluation/compare_direction_geometry/params.py)；[src/mi/operators/evaluation/compare_direction_geometry/spec.py](../../../src/mi/operators/evaluation/compare_direction_geometry/spec.py)。
