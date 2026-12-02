# `rome.compute_update`

[English](rome_compute_update.md) | [中文](rome_compute_update_ZH.md)

为单条事实求解 ROME 单层 rank-one 权重增量。

## 最小用法

data 恰好一条记录，含 input、subject、target；subject 必须可唯一定位，target 为前缀保持的非空接续。moment 是同模型同 layer 的 mlp.post_activation 未中心化二阶矩。

**当前限制：** moment 不是中心化协方差；模型/层/组件/矩阵对称性和维度必须相符，除数接近 0 会失败。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/rome/rome_single_edit.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: compute_rome_update
  operator: rome.compute_update
  inputs:
    data: $env.data.single_edit
    moment: $env.assets.rome_moment
    contexts: $env.assets.rome_contexts
  params:
    layer: 17
    preconditioning_solver: repository_inverse
    emit_diagnostics: true
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `contexts` | `Asset` | 否 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `moment` | `ActivationSecondMoment` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `diagnostics` | `RomeUpdateDiagnostics` | 否；启用条件见下文 |
| `updates` | `WeightUpdateSet` | 是；任务分支差异以下文为准 |

updates 为 WeightUpdateSet，含 base_model_fingerprint、method、request_ids、updates:[{parameter,shape,delta,rank:1}]；diagnostics 条件输出 RomeUpdateDiagnostics。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

计算权重增量并可临时优化目标向量；不把增量应用到基础模型。后续需 `apply_weight_updates`。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layer` | integer；≥0 | 必填 | 从 0 开始的单个 MLP 编辑层号，必须匹配 moment.layer。 |
| `preconditioning_solver` | `"stable_solve"` / `"repository_inverse"` | `"stable_solve"` | stable_solve 给 moment 加 1e-6×max(mean(abs(diag)),1) 的 ridge 后求解；repository_inverse 直接 inverse(moment).float() 乘 key，奇异/不安全时报错。 |
| `optimization` | `OptimizationCompatParams` 对象（见嵌套定义） 或 null | `null` | 可选兼容对象，内容合并到同名顶层字段；与显式顶层值冲突时报错。steps 是 optimization_steps 的旧名；不推荐混写。 |
| `optimization_steps` | integer；>0 | `20` | 目标向量优化的最大损失评估次数，最后一次只评估不做 Adam 更新；因此最多 steps−1 次参数更新。 |
| `learning_rate` | number；>0.0 | `0.5` | 只优化临时目标向量 delta 的 Adam 学习率，不训练语言模型权重。 |
| `weight_decay` | number；≥0.0 | `0.5` | 显式向量正则项的权重：系数×\|\|delta\|\|/\|\|初始表示\|\|²，不是 Adam 的 weight_decay。 |
| `kl_factor` | number；≥0.0 | `0.0625` | 保留 prompt 上 KL(编辑后分布\|\|干净分布) 项的非负系数。 |
| `clamp_norm_factor` | number；>0.0 | `4.0` | 每次更新后限制 \|\|delta\|\| ≤ 因子×\|\|初始表示\|\|；正数。 |
| `early_stop_loss` | number；≥0.0 或 null | `0.05` | 总损失严格低于此阈值则提前停止；null 关闭。嵌套 optimization 中的 null 仅表示不覆盖顶层，关闭请填顶层 null。 |
| `preservation_template` | string | `"{subject} is a"` | 保留分布使用的文本模板，必须恰好一个 {subject}；主体在渲染文本中须可定位。 |
| `emit_diagnostics` | boolean | `false` | true 额外输出 diagnostics 与求解/目标向量 tensor sidecar；false 只输出 updates。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `OptimizationCompatParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `optimization_steps` | integer；>0 或 null | `null` | 目标向量优化的最大损失评估次数，最后一次只评估不做 Adam 更新；因此最多 steps−1 次参数更新。 嵌套 null 表示不覆盖顶层。 |
| `steps` | integer；>0 或 null | `null` | optimization_steps 的旧名；同时提供须同值。 |
| `learning_rate` | number；>0.0 或 null | `null` | 只优化临时目标向量 delta 的 Adam 学习率，不训练语言模型权重。 嵌套 null 表示不覆盖顶层。 |
| `weight_decay` | number；≥0.0 或 null | `null` | 显式向量正则项的权重：系数×\|\|delta\|\|/\|\|初始表示\|\|²，不是 Adam 的 weight_decay。 嵌套 null 表示不覆盖顶层。 |
| `kl_factor` | number；≥0.0 或 null | `null` | 保留 prompt 上 KL(编辑后分布\|\|干净分布) 项的非负系数。 嵌套 null 表示不覆盖顶层。 |
| `clamp_norm_factor` | number；>0.0 或 null | `null` | 每次更新后限制 \|\|delta\|\| ≤ 因子×\|\|初始表示\|\|；正数。 嵌套 null 表示不覆盖顶层。 |
| `early_stop_loss` | number；≥0.0 或 null | `null` | 总损失严格低于此阈值则提前停止；null 关闭。嵌套 optimization 中的 null 仅表示不覆盖顶层，关闭请填顶层 null。 嵌套 null 表示不覆盖顶层。 |

### 执行规则与组合约束

在 contexts 的主体末 token 采集 key 并平均，预条件化为单位方向；在 mlp.output 优化目标值；求 rank-one 输出投影增量。不会应用到基础模型，需后续 apply_weight_updates。

contexts 可省略（有效为 {input}），或引用 {templates:[字符串...]} 的 Asset；每个模板恰好包含一次 {input}，渲染后主体仍须唯一可定位。ROME 将多个资产的模板展平。moment 的 matrix 为有限对称方阵；带 model_fingerprint/base_model 时须匹配，缺失指纹则校验 model_revision。增量 parameter 使用公共坐标，delta 布局为 [residual输出,MLP神经元输入]。

### 源码位置

[src/mi/operators/editing/rome/operator.py](../../../src/mi/operators/editing/rome/operator.py)；[src/mi/operators/editing/rome/params.py](../../../src/mi/operators/editing/rome/params.py)；[src/mi/operators/editing/rome/spec.py](../../../src/mi/operators/editing/rome/spec.py)。
