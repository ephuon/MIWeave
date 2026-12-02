# 版本与兼容性

[English](compatibility.md) | [中文](compatibility_ZH.md)

当前配置版本为 `mi.core/v1`，它与 Python 包版本是两个不同的版本标识。
配置字段见 [配置参考](core_ir_ZH.md)，运行规则见 [使用指南](usage_ZH.md)。

## 已有配置的行为

Core v1 拒绝未知配置字段和未知算子参数，不静默改变数据含义或科学变体。
兼容更新可增加可选字段或新算子，但不改变已有字段的默认值。
相对路径基准、模型层编号、token 坐标、参数含义、端口类型、模型修改方式
及结果来源规则保持兼容。升级时如需调整已有配置，应按对应版本的迁移说明操作。

重复运行可以复用兼容的步骤缓存；实现版本、资源或配置发生变化时，
可能重新计算。旧结果及其依赖文件的保留方式见
[结果与缓存](execution_ZH.md#结果与缓存)。

注册了参数结构不等于当前环境能够执行该算子。
`static` 检查配置组合，后续阶段还检查实际实现、后端和资源。
运行前通过累计 `output` 预检，见 [校验阶段](execution_ZH.md#运行与校验)。

## 旧参数名称

以下旧名称仍为兼容已有 Core v1 配置而接受。新配置建议使用规范名称；
多数别名允许新旧名称同值共存，冲突时报错；`capture_activations` 的
`tokens` 与 `token_selector` 必须二选一，即使值相同也不能同时提供。

| 算子 | 规范名称 | 兼容旧名称 |
|---|---|---|
| `capture_activations` | `tokens` | `token_selector` |
| `train_probe` | `controls` | `zero_input_control` |
| `compute_v_information` | `probability_offset` | `epsilon` |
| `generate_text` | `strategy` | `decoding` |
| `evaluate_generations` | `strip_whitespace` | `strip` |
| `define_intervention` | `action`、`schedule`、`alignment`、`factor` | `mode`、`scope`/`apply_during`、`position`、`value` |
| `rome.compute_update`、`memit.compute_updates` | 顶层优化参数 | 嵌套 `optimization` |
| `compute_activation_frequency` | `activation_threshold` | `condition: {op: gt, value: ...}` |
| `style_neurons.steer_decode` | 嵌套 `generation` | 平铺的 generation 参数 |

各名称的类型、允许组合和科学含义仍以对应算子的参数说明为准。
