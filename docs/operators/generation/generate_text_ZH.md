# `generate_text`

[English](generate_text.md) | [中文](generate_text_ZH.md)

进行 greedy 或 top-k/nucleus 采样生成，并可按 schedule 应用方向干预。

## 最小用法

data 为普通单输入，每条恰好一个编码窗口；可选 model 与 planlist。生成从完整有效 prompt 后接续，不自动用回答 span 截断 prompt。

**当前限制：** 采样种子含 step_id、record_id、return_index，所以不同步骤即使相同 runtime seed，也不共享随机数序列。共享执行器同时应用 planlist 全部计划，不按组拆分。 方向加法在无 KV cache 的 decode 重算路径当前定位到首 token；详情见 define_intervention。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/activation_additions/activation_additions.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: generate_baseline
  operator: generate_text
  inputs:
    data: $env.data.generation_prompts
  params:
    strategy: sample
    max_new_tokens: 40
    top_p: 0.3
    frequency_penalty: 1.0
    num_return_sequences: 5
    emit_trace: true
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `planlist` | `InterventionPlanList` | 否 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `generations` | `GenerationTable` | 是；任务分支差异以下文为准 |
| `trace` | `GenerationTrace` | 否；启用条件见下文 |

generations 为 GenerationTable，rows 含 record_id、return_index、group_values/groups、generated_token_ids/generated_ids、generated_text/continuation、finish_reason（length/eos）、input；trace 为可选 GenerationTrace。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `strategy` | `"greedy"` / `"sample"` 或 null | `null` | greedy 取最高 logit；sample 在过滤后的概率分布中抽样。 |
| `decoding` | `"greedy"` / `"sample"` 或 null | `null` | strategy 的兼容名称，同时填写必须相同；两者都省略有效 greedy。 |
| `max_new_tokens` | integer；>0 | `10` | 每条返回序列最多新增的 token 数，不含 prompt；遇 EOS 可提前结束。 |
| `max_total_tokens` | integer；>0 或 null | `null` | 可选有效 prompt+新增 token 总上限；必须大于每条有效 prompt 长度，实际新增上限取两种限制较小值。 |
| `stop_on_eos` | boolean | `true` | true 生成 EOS 后结束，要求 tokenizer 有 EOS；EOS 保留在 IDs 中但文本解码跳过 special tokens。 |
| `temperature` | number；>0.0 | `1.0` | 仅 sample：logits 除以正 temperature；越小越集中。 |
| `top_k` | integer；≥0 | `0` | 仅 sample：0 不过滤，否则只保留最高 k 项，超过词表时截至词表大小。 |
| `top_p` | number；>0.0；≤1.0 | `1.0` | 仅 sample：累计概率 nucleus 阈值 (0,1]，1 不过滤；这是可自定义参数。 |
| `frequency_penalty` | number；≥0.0 | `0.0` | 仅 sample：每次从 token logit 减去 penalty×出现次数；次数含有效 prompt 和已经生成的 token。 |
| `num_return_sequences` | integer；>0 | `1` | 每条输入生成的序列数，各 return_index 使用独立派生种子。 |
| `emit_trace` | boolean | `false` | true 输出 trace，只记录每条输入 return_index=0 的有效 prompt IDs 和第一次生成前 logits。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

greedy 要求 temperature=1、top_k=0、top_p=1、frequency_penalty=0、num_return_sequences=1。sample 依次应用频率惩罚、温度、top-k、top-p，再 CPU multinomial。支持的计划按 schedule 在 prompt/decode 生效。

### 源码位置

[src/mi/operators/generation/generate_text/operator.py](../../../src/mi/operators/generation/generate_text/operator.py)；[src/mi/operators/generation/generate_text/params.py](../../../src/mi/operators/generation/generate_text/params.py)；[src/mi/operators/generation/generate_text/spec.py](../../../src/mi/operators/generation/generate_text/spec.py)。
