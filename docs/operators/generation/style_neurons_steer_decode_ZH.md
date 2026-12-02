# `style_neurons.steer_decode`

[English](style_neurons_steer_decode.md) | [中文](style_neurons_steer_decode_ZH.md)

置零选定的风格神经元，并以对比解码生成文本。

## 最小用法

selection 来自 style_neurons.select_source_only，组件 mlp.nonlinearity_output，模型指纹一致；data 必须声明其 group_dimension 且全部记录属于 source_group。模型需 KV cache 和中间 logits。

**当前限制：** style_layers 的 candidate_layers:null 显式值会得到空候选并报错；省略才使用 last_four_before_final。候选数字是 early-exit 深度，0 是 embedding，d 是 block d−1 输出。至少两个候选。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/sneuron.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: steer
  operator: style_neurons.steer_decode
  inputs:
    data: $env.data.transfer
    selection: $steps.selection.selection
  params:
    contrast:
      mode: style_layers
      candidate_layers:
      - 0
      - 1
      relative_top: 0.1
    generation:
      max_new_tokens: 2
      decoding: greedy
      stop_on_eos: false
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `selection` | `Selection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `diagnostics` | `StyleNeuronDiagnostics` | 否；启用条件见下文 |
| `generations` | `GenerationTable` | 是；任务分支差异以下文为准 |

generations 为 GenerationTable，含 intervention_forward_count、premature_layer_counts；diagnostics 条件输出 StyleNeuronDiagnostics。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `contrast` | `StyleContrastParams` 对象（见嵌套定义） | `{"mode":"style_layers","candidate_layers":null,"relative_top":0.1}` | style_layers 使用经置零模型的成熟/提前层对比；reference_model 将经置零模型与未置零原模型的同序列输出对比。嵌套格式见下方。 |
| `generation` | `StyleGenerationParams` 对象（见嵌套定义） 或 null | `null` | 推荐使用嵌套生成对象；不能与任何显式顶层生成兼容字段混用（包含 null）。 |
| `max_new_tokens` | integer；>0 或 null | `null` | 顶层兼容字段；省略有效 256，含义同 generation.max_new_tokens。 |
| `decoding` | `"greedy"` / `"sample"` 或 null | `null` | 顶层兼容字段；greedy 或 sample，省略有效 greedy。 |
| `temperature` | number；>0.0 或 null | `null` | 顶层兼容字段；sample 的温度，省略有效 0.9。 |
| `top_k` | integer；≥0 或 null | `null` | 顶层兼容字段；sample 最高 k 项过滤，0 关闭。 |
| `top_p` | number；>0.0；≤1.0 或 null | `null` | 顶层兼容字段；sample 的 nucleus 阈值，省略有效 0.95，可自定义。 |
| `repetition_penalty` | number；>0.0 或 null | `null` | 顶层兼容字段；省略有效 1.2，greedy/sample 都生效。已出现 token 正分除惩罚，负分乘惩罚。 |
| `stop_on_eos` | boolean 或 null | `null` | 顶层兼容字段；省略有效 true。 |
| `emit_diagnostics` | boolean | `false` | 仅 contrast.mode:style_layers 支持 true；输出每步 logits/jsd/APC/分数等 sidecar，reference_model 开启会报错。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `StyleContrastParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"style_layers"` / `"reference_model"` | `"style_layers"` | style_layers：经置零模型的成熟/提前层对比；reference_model：经置零模型减未置零原模型。 |
| `candidate_layers` | `"last_four_before_final"` 或 list[integer；≥0] 或 null | `null` | style_layers 省略有效 last_four_before_final（深度 max(0,L−4)…L−1）；显式数组至少两项不重复；显式 null 为空候选会失败。reference_model 禁止非 null 值。 |
| `relative_top` | number；≥0.0；≤1.0 | `0.1` | [0,1]，只保留成熟概率至少为最大成熟概率此比例的 token；0 关闭。 |

#### `StyleGenerationParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `max_new_tokens` | integer；>0 | `256` | 新增 token 上限。 |
| `decoding` | `"greedy"` / `"sample"` | `"greedy"` | greedy 取惩罚后最高分，sample 再按过滤概率抽样。 |
| `temperature` | number；>0.0 | `0.9` | 仅 sample 的正温度。 |
| `top_k` | integer；≥0 | `0` | 仅 sample：0 关闭，否则保留最高 k 项。 |
| `top_p` | number；>0.0；≤1.0 | `0.95` | 仅 sample 的 nucleus 概率阈值 (0,1]，1 关闭，可自定义。 |
| `repetition_penalty` | number；>0.0 | `1.2` | 对已出现 token 的符号相关重复惩罚，greedy/sample 都有效；1 关闭。 |
| `stop_on_eos` | boolean | `true` | true 遇 EOS 停止；false 继续至长度上限。 |

### 执行规则与组合约束

每次 prompt/decode 前向都置零选中神经元。style_layers 逐 token 选最大 JSD 提前深度并对比；reference_model 用经置零最终 log probability 减原模型最终 log probability。按成熟概率 relative_top 过滤后解码。

### 源码位置

[src/mi/operators/generation/style_neurons_steer_decode/operator.py](../../../src/mi/operators/generation/style_neurons_steer_decode/operator.py)；[src/mi/operators/generation/style_neurons_steer_decode/params.py](../../../src/mi/operators/generation/style_neurons_steer_decode/params.py)；[src/mi/operators/generation/style_neurons_steer_decode/spec.py](../../../src/mi/operators/generation/style_neurons_steer_decode/spec.py)。
