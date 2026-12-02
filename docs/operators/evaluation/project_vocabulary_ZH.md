# `project_vocabulary`

[English](project_vocabulary.md) | [中文](project_vocabulary_ZH.md)

把指定层的隐藏表示投影到词表，分析中间层预测。

## 最小用法

data 单窗口输入；模型须实现 intermediate_logits（模型 final_norm 后接原输出头）；候选字段需保留到记录。

**当前限制：** all_valid 不会逐 token 产生一行，当前仍取所选范围最后一个。候选 ID 应显式保证在词表范围内；字符串需恰好编码一个 token。 不要向 tokens 填 position/scope：当前采集 helper 不接受这些键。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/llm_latent_language/llm_latent_language.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: project_latent_vocabulary
  operator: project_vocabulary
  inputs:
    data: $env.data.translation_and_cloze
  params:
    tokens:
      mode: last
    candidate_token_fields:
      english: english_token_ids
      target_language: target_token_ids
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `projections` | `VocabularyProjectionTable` | 是；任务分支差异以下文为准 |

projections 为 VocabularyProjectionTable，rows 含 layer、top_tokens（ID/文本/logit/probability/rank）、entropy_bits、candidate_masses、groups。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `component` | `"layer.output"` | `"layer.output"` | 固定 layer.output。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 或目标层列表，各层独立投影。 |
| `tokens` | `TokenSelectorParams` 对象（见嵌套定义） | `{"mode":"last","field":null,"position":null,"scope":null}` | TokenSelectorParams 对象；实际支持 {mode:last}、{mode:all_valid}、{mode:span,field:answer_span}。当前最终只取所选 token 的最后一个；显式 position/scope 虽通过参数校验，采集 helper 会拒绝。 |
| `normalization` | `"model_final_norm"` | `"model_final_norm"` | 固定 model_final_norm，使用模型实际最终归一化。 |
| `head` | `"model_output"` | `"model_output"` | 固定 model_output，使用模型实际输出词表头。 |
| `top_k` | integer；>0 | `10` | 每行最多返回 k 个最高概率词，至词表大小为止；同分 token ID 升序。 |
| `candidate_token_fields` | 对象 | `{}` | 对象：显示名称→记录字段名，或显示名称→{field:字段名}。字段值须为唯一实际 token ID/单 token 字符串的数组；求对应概率和。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `TokenSelectorParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` 或 null | `null` | last 取最后有效 token；span 取命名区间；all_valid 取全部有效 token；null 与其他字段组合解析，实际支持范围以本页规则为准。 当前投影最后只使用所选范围最后一个向量。 |
| `field` | string 或 null | `null` | mode:span 的命名区间字段；必须在数据中声明。 当前投影最后只使用所选范围最后一个向量。 |
| `position` | `"last"` / `"all"` 或 null | `null` | 参数模型虽允许，实际采集 helper 拒绝显式此键；请省略，用 mode/field 选择。 |
| `scope` | `"input"` / `"prefill"` / `"generated"` 或 null | `null` | 参数模型虽允许，实际采集 helper 拒绝显式此键；请省略，用 mode/field 选择。 |

### 执行规则与组合约束

对每层选中区间最后一个向量应用模型原 final_norm 和输出头，计算概率、全词表 entropy_bits 及候选概率质量。

### 方法参考

[*Do Llamas Work in English? On the Latent Language of Multilingual Transformers*](https://aclanthology.org/2024.acl-long.820/)；[`d0e4f292f204d69bf9bc51cbe35e73e4f66e896f`](https://github.com/epfl-dlab/llm-latent-language/commit/d0e4f292f204d69bf9bc51cbe35e73e4f66e896f)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/evaluation/project_vocabulary/operator.py](../../../src/mi/operators/evaluation/project_vocabulary/operator.py)；[src/mi/operators/evaluation/project_vocabulary/params.py](../../../src/mi/operators/evaluation/project_vocabulary/params.py)；[src/mi/operators/evaluation/project_vocabulary/spec.py](../../../src/mi/operators/evaluation/project_vocabulary/spec.py)。
