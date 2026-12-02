# `cooccurrence.measure_factual_cooccurrence`

[English](cooccurrence_measure_factual_cooccurrence.md) | [中文](cooccurrence_measure_factual_cooccurrence_ZH.md)

统计事实主体与客体的语料共现次数，并评估模型事实回答。

## 最小用法

facts/all_facts/corpus 是带 checksum 的 DatasetView；protocol 和三个冻结 NLTK 资产必填。facts 含 uid、source_index、subj、rel_id、truncated_input、output；all_facts 至少 subj/rel_id/output；corpus 含正文。

**当前限制：** 共现单位是规范化后的语料块，不是原始文档出现总次数；长于 3 个规范化词的实体不会由此 n-gram 匹配命中。此算子不是任意数据开箱即用的通用事实评分器。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/impact_of_cooccurrence/impact_of_cooccurrence_repository_variant.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: measure_cooccurrence
  operator: cooccurrence.measure_factual_cooccurrence
  inputs:
    facts: $env.data.facts
    all_facts: $env.data.all_facts
    corpus: $env.data.corpus
    protocol: $env.assets.protocol
    nltk_punkt: $env.assets.nltk_punkt
    nltk_punkt_tab: $env.assets.nltk_punkt_tab
    nltk_stopwords: $env.assets.nltk_stopwords
  params:
    model_source: EleutherAI/gpt-neo-125m
    model_revision: 21def0189f5705e2521767faed922f1f15e7d7db
    tokenizer_revision: 21def0189f5705e2521767faed922f1f15e7d7db
    expected_fact_count: 256
    expected_document_count: 10000
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `facts` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `all_facts` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `corpus` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `protocol` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `nltk_punkt` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `nltk_punkt_tab` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `nltk_stopwords` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `report` | `FactualCooccurrenceReport` | 是；任务分支差异以下文为准 |

report 为 FactualCooccurrenceReport，records 含概率、hits@1/10/100、主体/客体/共同块计数及箱号；aggregates 含分箱统计与不确定度。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `model_source` | string | 必填 | protocol 中 model 与 tokenizer 的 source 字符串。 |
| `model_revision` | string | 必填 | 实际模型 revision，须与协议一致。 |
| `tokenizer_revision` | string | 必填 | 实际 tokenizer revision，须与协议一致。 |
| `expected_fact_count` | integer；>0 | 必填 | facts 的精确条数，UID 必须唯一且顺序匹配协议 selection.uids。 |
| `expected_document_count` | integer；>0 | 必填 | corpus 的精确文档数，不是分块数。 |
| `batch_size` | integer；>0 | `8` | 模型评分批量，正整数。 |
| `max_length` | integer；>0 | `128` | prompt+单 token 答案+EOS 的最大完整长度；超长报错，不截断；右补 pad 至此长度。 |
| `chunk_tokens` | integer；>0 | `2048` | 按 NLTK 规范化后的词分块，每块最多此数量；不是模型 tokenizer token 数。 |
| `corpus_text_field` | string | `"text"` | corpus 每条记录的非空文本字段。 |
| `bins` | list[integer；≥0] | `[0,10,100,1000,10000,100000]` | 非空、严格递增的非负计数边界，用 numpy.digitize 产生区间编号。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

英语 NLTK 分词、转小写并去停用词/指定标点；每块枚举 1–3 gram，主体/客体在块内存在各计 1，共同存在计 1。模型在 prompt 最后位置预测空格前导的单 token 客体；概率用原 logits，hits 排名排除停用词和同主体/关系的其他正确客体。

protocol.schema_version 必须为 impact-of-cooccurrence-protocol/v1；model/tokenizer 对象与参数一致；resources 精确包含 facts_sha256/all_facts_sha256/corpus_sha256（无 sha256: 前缀）；selection.uids 与 facts UID 顺序相同。NLTK 资产目录的准备见[专用数据准备](../../../reproduce/impact_of_cooccurrence/README_ZH.md#数据准备)，运行不下载资源。

### 源码位置

[src/mi/operators/evaluation/cooccurrence/operator.py](../../../src/mi/operators/evaluation/cooccurrence/operator.py)；[src/mi/operators/evaluation/cooccurrence/params.py](../../../src/mi/operators/evaluation/cooccurrence/params.py)；[src/mi/operators/evaluation/cooccurrence/spec.py](../../../src/mi/operators/evaluation/cooccurrence/spec.py)。
