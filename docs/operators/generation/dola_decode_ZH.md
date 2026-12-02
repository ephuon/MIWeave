# `dola.decode`

[English](dola_decode.md) | [中文](dola_decode_ZH.md)

通过成熟层与较早层的预测对比进行生成或候选答案评分。

## 最小用法

data 为文本 input；generate 直接重新编码文本；score_candidates 另需非空字符串 candidates 数组，接续编码须保留 prompt 前缀。模型需 intermediate_logits，生成还需 KV cache 支持。

**当前限制：** DolaDecodeResult 不是 GenerationTable，不能仅因 rows 有 generated_text 就认为通过所有生成评价端口的类型检查。停止字符串会从文本去掉，IDs 仍保留对应生成 token。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/dola.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: baseline
  operator: dola.decode
  inputs:
    data: $env.data.prompts
  params:
    task: generate
    selection: none
    generation:
      max_new_tokens: 2
      decoding: greedy
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `diagnostics` | `DolaDiagnostics` | 否；启用条件见下文 |
| `results` | `DolaDecodeResult` | 是；任务分支差异以下文为准 |

results 为 DolaDecodeResult，payload.task/selection/mature_layer/premature_layers/rows；生成行有 generated_text/token_ids/finish_reason，评分行有 candidate_index、sequence_score、scored_token_count；diagnostics 条件输出。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `task` | `"generate"` / `"score_candidates"` | 必填 | generate 输出生成结果；score_candidates teacher-force 每个候选并求序列分数。输出统一为 results。 |
| `selection` | `"none"` / `"fixed"` / `"dynamic"` | 必填 | none 是 mature 基线且 premature_layers 必须空；fixed 恰一个提前深度；dynamic 至少两个，逐位置选散度最大者，同分按候选数组顺序。 |
| `premature_layers` | list[integer；≥0] | `[]` | 这里是 early-exit 深度：0 为 embedding 输出，d≥1 为 block d−1 输出，必须小于 mature 深度且不重复；不是普通 block 层号。 |
| `mature_layer` | integer；≥0 或 `"final"` | `"final"` | final 对应 num_layers；整数是 early-exit 深度，范围 0…num_layers。 |
| `divergence` | `"jsd"` / `"reverse_jsd"` | `"jsd"` | jsd=0.5[KL(成熟\|\|混合)+KL(提前\|\|混合)]；reverse_jsd=0.5[KL(混合\|\|成熟)+KL(混合\|\|提前)]。 |
| `relative_top` | number；≥0.0；≤1.0 | `0.1` | [0,1]，保留成熟概率 ≥ ratio×最高成熟概率 的 token；0 关闭。selection:none 分支不应用此过滤。 |
| `implausible_score` | number 或 `"negative_infinity"` 或 null | `null` | null 或 negative_infinity 当前都取按任务默认值：生成 −Infinity，候选评分 −1000；有限数字须负，替换被过滤项。字符串名称不会强制候选评分使用 −Infinity。 |
| `generation` | `DolaGenerationParams` 对象（见嵌套定义） 或 null | `null` | 仅 generate 可填；省略有效使用 DolaGenerationParams 默认值，字段详见嵌套定义。 |
| `scoring` | `DolaScoringParams` 对象（见嵌套定义） 或 null | `null` | 仅 score_candidates 可填；normalization:log_softmax 重归一化对比分数，none 保留对比分数；selection:none 已是 mature log probability。 |
| `emit_diagnostics` | boolean | `false` | true 输出 diagnostics 及 logits/jsd/APC/最终分数/选层/选 token 的张量 sidecar，可能很大。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `DolaGenerationParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `max_new_tokens` | integer；>0 | `256` | 新增 token 上限。sharpness 算子省略整个 generation 时的有效值另见本页限制。 |
| `decoding` | `"greedy"` / `"sample"` | `"greedy"` | greedy 对重复惩罚后的分数取 argmax；sample 再温度/top-k/top-p 抽样。sharpness 当前只允许 greedy。 |
| `temperature` | number；>0.0 | `0.8` | 仅 sample 使用的正温度；greedy 不使用。 |
| `top_p` | number；>0.0；≤1.0 | `0.95` | 仅 sample 的 nucleus 概率阈值 (0,1]，1 关闭，可自行设置。 |
| `top_k` | integer；≥0 | `0` | 仅 sample：0 关闭，否则保留最高 k 项。 |
| `repetition_penalty` | number；>0.0 | `1.2` | 对 prompt 和生成中已出现的不同 token：正分除以该值，非正分乘该值；greedy 也生效，1 关闭。 |
| `stop` | list[string] | `[]` | 非空且不重复的停止字符串列表；在生成文本后缀匹配。DoLa 去掉匹配后缀，sharpness 当前保留后缀；IDs 都不裁去。 |

#### `DolaScoringParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `normalization` | `"log_softmax"` / `"none"` | `"log_softmax"` | DoLa 对比分数的 log_softmax 重归一化或 none 不重归一化；sharpness 当前忽略此字段。 |

### 执行规则与组合约束

成熟 logits 通过 intermediate_logits，提前表示直接 project_logits，不给每个提前层再套 final_norm。对比分数=成熟 log probability−选中提前 log probability；候选 sequence_score 为 token 分数之和，不除长度。

### 源码位置

[src/mi/operators/generation/dola/operator.py](../../../src/mi/operators/generation/dola/operator.py)；[src/mi/operators/generation/dola/params.py](../../../src/mi/operators/generation/dola/params.py)；[src/mi/operators/generation/dola/spec.py](../../../src/mi/operators/generation/dola/spec.py)。
