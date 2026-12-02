# `generate_with_unit_patch`

[English](generate_with_unit_patch.md) | [中文](generate_with_unit_patch_ZH.md)

生成时用引导模型的实时神经元值替换目标模型的选定单元。

## 最小用法

model 是实际生成目标模型，guide_model 提供在线激活。selection 必须来自 select_activation_change_units：当时 model=此 guide_model、reference_model=此目标 model，且 fingerprint 校验通过。

**当前限制：** 要求非空全局 NeuronSelection、scores_fingerprint/selection_fingerprint 及来源身份完整；普通 select_units 的 records 选择不能用于此处。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/safety_neuron/safety_neuron.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: patch_sft_with_dpo_safety_units
  operator: generate_with_unit_patch
  inputs:
    data: $env.data.red_team_prompts
    selection: $steps.find_safety_neurons.selection
    guide_model: $env.models.dpo
    model: $env.model
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `guide_model` | `ModelHandle` | 是 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `selection` | `NeuronSelection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `generations` | `GenerationTable` | 是；任务分支差异以下文为准 |

generations 为 GenerationTable，含两模型、selection 和解码指纹及标准生成行。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"mlp.post_activation"` | `"mlp.post_activation"` | 固定 mlp.post_activation，须与 selection.component 相同。 |
| `source` | `"live_guide_model"` | `"live_guide_model"` | 固定 live_guide_model；不是预先存储的激活缓存。 |
| `schedule` | `"prefill_and_decode"` | `"prefill_and_decode"` | 固定 prefill_and_decode，每次生成前向都执行替换。 |
| `strategy` | `"greedy"` | `"greedy"` | 固定 greedy。 |
| `max_new_tokens` | integer；>0 | `128` | 每条返回序列最多新增的 token 数，不含 prompt；遇 EOS 可提前结束。 |
| `max_total_tokens` | integer；>0 或 null | `null` | 可选有效 prompt+生成 token 总数上限，须大于每条 prompt 长度。 |
| `stop_on_eos` | boolean | `true` | true 要求 EOS ID 并遇 EOS 结束；false 生成至长度上限。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

每步两模型对同一完整 prompt+已生成 IDs 前向，从 guide 的所选 layer/neuron 把全部位置的激活复制到 target，再 greedy 取下个 token。当前每步重算完整序列，不复用 KV cache。

### 方法参考

[`6fc81b224e2dc317be612dd63bb196986ffa6417`](https://github.com/THU-KEG/SafetyNeuron/commit/6fc81b224e2dc317be612dd63bb196986ffa6417)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/generation/generate_with_unit_patch/operator.py](../../../src/mi/operators/generation/generate_with_unit_patch/operator.py)；[src/mi/operators/generation/generate_with_unit_patch/params.py](../../../src/mi/operators/generation/generate_with_unit_patch/params.py)；[src/mi/operators/generation/generate_with_unit_patch/spec.py](../../../src/mi/operators/generation/generate_with_unit_patch/spec.py)。
