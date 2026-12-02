# `evaluate_generation_quality`

[English](evaluate_generation_quality.md) | [中文](evaluate_generation_quality_ZH.md)

用空白分词计算生成文本的 n-gram 熵和词频向量参考相似度。

## 最小用法

data 与 generations 按 record_id 对齐；reference_similarity 使用每组第一条样本的 reference（字符串或字符串数组）。scorer 端口可省略且当前不读取。

**当前限制：** 当前不使用 TF-IDF、NLTK tokenizer 或外部 scorer；同组 reference 不同时不会逐条参考比较。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/memit/memit_mass_edit.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: baseline_generation_quality
  operator: evaluate_generation_quality
  inputs:
    generations: $steps.baseline_generations.generations
    data: $env.data.generation_evaluation
  params:
    group_by: edit_case
    text_scope: input_and_continuation
    generated_text_normalization: nfkd_cleanup
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `generations` | `GenerationTable` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `scorer` | `Asset` | 否 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `metrics` | `MetricTable` | 是；任务分支差异以下文为准 |

metrics 为 MetricTable，payload 仅 group_dimension、group_rows、overall、ngram_entropy、count；顶层 ngram_entropy 的各阶键当前重复同一总体聚合值，不是各阶独立熵。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `group_by` | string 或 null | `null` | 按此已声明分组独立统计；null 合为一组。 |
| `metrics` | list[`"ngram_entropy"` / `"reference_similarity"`] | `["ngram_entropy","reference_similarity"]` | ngram_entropy：基于空白分词的 n-gram 经验熵；reference_similarity：生成与参考的原始词频向量余弦。 |
| `ngram_orders` | list[integer；>0] | `[2,3]` | 非空、严格递增的正 n 阶数；每条生成必须至少有对应长度的空白分词。 |
| `ngram_weights` | list[number；>0.0] | `[0.6666666667,1.3333333333]` | 与 orders 等长的正权重；每条文本得分=sum(weight×entropy)/阶数，权重不自动归一化。 |
| `entropy_base` | number；>1.0 | `2.0` | 熵的对数底，必须 >1；默认 2 为 bit。 |
| `text_scope` | `"continuation"` / `"input_and_continuation"` | `"continuation"` | continuation 只用生成部分；input_and_continuation 直接拼接 input+生成文本（不另插分隔符）。 |
| `generated_text_normalization` | `"none"` / `"nfkd_cleanup"` | `"none"` | none 不处理；nfkd_cleanup 做 NFKD、将双换行替换为空格并移除 <\|endoftext\|>。不自动小写或去标点。 |
| `normalization` | `"none"` / `"nfkd_cleanup"` 或 null | `null` | 规范化兼容名称；非 null 时使用它，与显式非 none 的主名称须一致。 |
| `reference_similarity` | boolean 或 null | `null` | 当前不读取此布尔兼容字段；是否计算仅由 metrics 列表决定。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

熵先逐文本算再组内平均；相似度将组内所有生成文本拼成一个词频向量，参考取组内第一条记录。overall 对组等权平均，不按 sample_count 加权。

### 源码位置

[src/mi/operators/evaluation/evaluate_generation_quality/operator.py](../../../src/mi/operators/evaluation/evaluate_generation_quality/operator.py)；[src/mi/operators/evaluation/evaluate_generation_quality/params.py](../../../src/mi/operators/evaluation/evaluate_generation_quality/params.py)；[src/mi/operators/evaluation/evaluate_generation_quality/spec.py](../../../src/mi/operators/evaluation/evaluate_generation_quality/spec.py)。
