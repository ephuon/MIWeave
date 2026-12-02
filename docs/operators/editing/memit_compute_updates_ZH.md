# `memit.compute_updates`

[English](memit_compute_updates.md) | [中文](memit_compute_updates_ZH.md)

为一批事实求解 MEMIT 多层知识编辑权重增量。

## 最小用法

data 非空，含 input、subject、target、edit_key；记录 ID、prompt 及 (subject,edit_key) 坐标分别唯一。moments 是按 layers 顺序的一层一份二阶矩列表。tokenizer 必须右 padding。

**当前限制：** 需要模型 lm_head.weight、final_norm 与相应公共坐标；线性系统不加自动 ridge，奇异时会失败。不要将列表中的 moment 当作跨层共用矩阵。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/memit/memit_mass_edit.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: compute_memit_updates
  operator: memit.compute_updates
  inputs:
    data: $env.data.mass_edits
    moments:
    - $steps.moment_l3.moment
    - $steps.moment_l4.moment
    - $steps.moment_l5.moment
    - $steps.moment_l6.moment
    - $steps.moment_l7.moment
    - $steps.moment_l8.moment
    contexts:
    - $env.assets.memit_base_context
    - $env.assets.memit_generated_contexts
  params:
    layers:
    - 3
    - 4
    - 5
    - 6
    - 7
    - 8
    moment_weight: 15000
    emit_diagnostics: true
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `contexts` | `Asset` 的引用列表 | 否 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `moments` | `ActivationSecondMoment` 的引用列表 | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `diagnostics` | `MemitUpdateDiagnostics` | 否；启用条件见下文 |
| `updates` | `WeightUpdateSet` | 是；任务分支差异以下文为准 |

updates 为 WeightUpdateSet，含每层公共输出投影坐标、shape 及 delta 的 float32 sidecar 描述符；diagnostics 条件输出 MemitUpdateDiagnostics（keys/残差/求解与目标）。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

计算权重增量并可临时优化目标向量；不把增量应用到基础模型。后续需 `apply_weight_updates`。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layers` | list[integer；≥0] | 必填 | 非空、严格递增且不重复的层号数组；moments 数量和顺序须完全对应。 |
| `moment_weight` | number；>0.0 | 必填 | 线性系统中二阶矩 C 的正权重：moment_weight×C+KKᵀ。越大越抑制偏离参考激活统计。 |
| `optimization` | `OptimizationCompatParams` 对象（见嵌套定义） 或 null | `null` | 可选兼容对象，内容合并到同名顶层字段；与显式顶层值冲突时报错。steps 是 optimization_steps 的旧名；不推荐混写。 |
| `optimization_steps` | integer；>0 | `25` | 目标向量优化的最大损失评估次数，最后一次只评估不做 Adam 更新；因此最多 steps−1 次参数更新。 |
| `learning_rate` | number；>0.0 | `0.5` | 只优化临时目标向量 delta 的 Adam 学习率，不训练语言模型权重。 |
| `weight_decay` | number；≥0.0 | `0.5` | 显式向量正则项的权重：系数×\|\|delta\|\|/\|\|初始表示\|\|²，不是 Adam 的 weight_decay。 |
| `kl_factor` | number；≥0.0 | `0.0625` | 保留 prompt 上 KL(编辑后分布\|\|干净分布) 项的非负系数。 |
| `clamp_norm_factor` | number；>0.0 | `0.75` | 每次更新后限制 \|\|delta\|\| ≤ 因子×\|\|初始表示\|\|；正数。 |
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

先在最后编辑层 layer.output 优化每条事实目标。再克隆工作模型按层求解，将剩余目标误差除以剩余层数，以 CPU float64 solve 求每层更新并临时应用到工作副本，再采下一层 keys。基础模型不变。

contexts 的每份 Asset 含非空 templates，每项恰好一个 {input}；省略为一组 [{input}]。MEMIT 先组内平均 key，再各组等权平均，不是把所有模板直接等权混合。moment 要求与 ROME 相同。目标优化在主体末位置加 delta，利用最终 residual→final_norm→lm_head 评分；KL 方向为编辑后对干净。增量应用交给 apply_weight_updates。

### 源码位置

[src/mi/operators/editing/memit/operator.py](../../../src/mi/operators/editing/memit/operator.py)；[src/mi/operators/editing/memit/params.py](../../../src/mi/operators/editing/memit/params.py)；[src/mi/operators/editing/memit/spec.py](../../../src/mi/operators/editing/memit/spec.py)。
