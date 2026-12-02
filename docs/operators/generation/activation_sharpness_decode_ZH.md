# `activation_sharpness_decode`

[English](activation_sharpness_decode.md) | [中文](activation_sharpness_decode_ZH.md)

按提示位置的激活熵调整生成或候选答案的解码分数。

## 最小用法

data 普通 input；评分另含非空 candidates 数组。模型必须有 lm_head，原始输出头直接作用于 info_layer 的 layer.output，不套 final_norm。

**当前限制：** generation 省略时实际只生成 1 token；显式 generation:{} 会先展开嵌套模型默认 max_new_tokens:256。temperature/top_k/top_p 在当前 greedy 中不用；repetition_penalty 与 stop 有效，stop 文本不裁去。候选评分不应用 DoLa/relative_top/scoring 选项。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/activation_decoding/activation_decoding.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: decode_with_sharpness
  operator: activation_sharpness_decode
  inputs:
    data: $env.data.questions
  params:
    task: generate
    info_layer: 26
    sharpness_scope: prompt_only
    alpha: 0.5
    generation:
      max_new_tokens: 256
      decoding: greedy
      repetition_penalty: 1.2
      stop:
      - '


        '
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `candidate_scores` | `CandidateScoreTable` | 否；启用条件见下文 |
| `diagnostics` | `SharpnessDecodeDiagnostics` | 是；任务分支差异以下文为准 |
| `generations` | `GenerationTable` | 否；启用条件见下文 |

generations 为 GenerationTable；candidate_scores 为 CandidateScoreTable，rows 含 base_score、sharpness_penalty、score、joint_token_count；diagnostics 为 SharpnessDecodeDiagnostics 的 prompt 熵均值/最大值。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `task` | `"generate"` / `"score_candidates"` | 必填 | generate 或 score_candidates；分别输出 generations 或 candidate_scores，diagnostics 始终存在。 |
| `info_layer` | integer；≥0 | 必填 | 从 0 开始的 block 层号，用于计算词表各 token 的位置熵。 |
| `projection` | `"raw_model_output_head"` | `"raw_model_output_head"` | 固定 raw_model_output_head：直接 lm_head(hidden)。 |
| `prompt_scope` | `"all_valid"` | `"all_valid"` | 固定 all_valid：原 prompt 全部有效位置。 |
| `sharpness_scope` | `"prompt_only"` / `"joint_teacher_forced"` 或 null | `null` | 省略时 generate 有效 prompt_only，score_candidates 有效 joint_teacher_forced；显式填写必须与任务匹配。 |
| `sharpness` | `"prompt_position_entropy"` | `"prompt_position_entropy"` | 固定 prompt_position_entropy：对每个词表 token 沿位置轴 softmax，求自然对数熵。 |
| `alpha` | number；≥0.0 | 必填 | 非负熵惩罚强度：score=base−alpha×entropy，0 关闭此惩罚。 |
| `relative_top` | number；>0.0；≤1.0 | `0.1` | (0,1]：生成按成熟概率 ≥ ratio×最大概率 过滤；当前候选评分不使用。 |
| `base_method` | `"mature"` / `"dola_dynamic"` | `"mature"` | mature 使用最终 log probability；dola_dynamic 生成时选提前层对比。当前候选评分始终 mature，忽略此选项。 |
| `premature_layers` | list[integer；≥0] | `[]` | 仅 dola_dynamic 生成：普通 block 层号（取 hidden_states[layer+1]），非空且有效。与 dola.decode 的 early-exit 深度含义不同。 |
| `mature_layer` | integer；≥0 或 `"final"` | `"final"` | dola_dynamic 生成仅接受 final 或 num_layers；其他分支当前不使用。 |
| `dola_divergence` | `"jsd"` / `"reverse_jsd"` | `"jsd"` | jsd/reverse_jsd 声明均接受，但当前 dola_dynamic 生成固定 reverse_jsd。 |
| `generation` | `DolaGenerationParams` 对象（见嵌套定义） 或 null | `null` | 仅 generate；当前只支持 decoding:greedy，sample 会报错。其余见嵌套定义与限制。 |
| `scoring` | `DolaScoringParams` 对象（见嵌套定义） 或 null | `null` | 仅 score_candidates；normalization 当前未读取，始终用成熟 log_softmax 的候选 token 总分。 |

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

生成在 prompt 上预计算每个词表项的位置熵，每步减同一熵惩罚再 greedy；候选评分对各自 joint prompt+candidate 重算熵，减去候选 token 的总熵惩罚。

### 源码位置

[src/mi/operators/generation/activation_sharpness_decode/operator.py](../../../src/mi/operators/generation/activation_sharpness_decode/operator.py)；[src/mi/operators/generation/activation_sharpness_decode/params.py](../../../src/mi/operators/generation/activation_sharpness_decode/params.py)；[src/mi/operators/generation/activation_sharpness_decode/spec.py](../../../src/mi/operators/generation/activation_sharpness_decode/spec.py)。
