# activation_additions

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `activation_additions.yaml`

从一对对比提示构造方向，用于采样生成及逐记录 teacher-forced 评分。当前评分不排除干预位置。

```bash
mi validate reproduce/activation_additions/activation_additions.yaml --phase static
mi inspect reproduce/activation_additions/activation_additions.yaml --resolved
mi run reproduce/activation_additions/activation_additions.yaml
```

### 输入与版本

- 模型：`gpt2-xl`；revision：`15ea56dee5df4983c59b2538573817e1667135e2`。
- `data.love_hate_pair`：`../data/activation_addition_pair.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "pair_id", "positive": "positive_prompt", "negative": "negative_prompt"}`；revision `未填写`，checksum `未填写`。
- `data.generation_prompts`：`../data/activation_addition_generation_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "prompt_id", "input": "prompt"}`；revision `未填写`，checksum `未填写`。
- `data.evaluation_corpus`：`../data/activation_addition_corpus.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "sentence_id", "input": "sentence", "topic": "topic"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[activation_additions](https://github.com/montemac/activation_additions.git)，commit `cc3178cb813b640cd9644cf656d43a51e28869bd`。
- 通过 TransformerLens 加载的同一固定 GPT-2 XL 模型快照：`openai-community/gpt2-xl`；固定 revision `15ea56dee5df4983c59b2538573817e1667135e2`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

方向文件恰好一条 paired 记录；生成及评分输入须容纳方向长度。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `love_hate_pair`（`activation_additions.yaml`） | `pair_id`: string 或 integer，文件内唯一<br>`positive_prompt`、`negative_prompt`: string |
| `generation_prompts`（`activation_additions.yaml`） | `prompt_id`: string 或 integer，文件内唯一<br>`prompt`: string |
| `evaluation_corpus`（`activation_additions.yaml`） | `sentence_id`: string 或 integer，文件内唯一<br>`sentence`、`topic`: string |

## 数据与方法说明

### Activation Addition 最小配置说明

`activation_additions.yaml` 用一个新公共算子和三个已有公共算子的窄扩展表达核心方法：

```text
paired prompt
└── build_direction
    ├── define_intervention(prompt_only, strength=4) ── generate_text
    ├── define_intervention(forward, strength=0) ────── score_model control
    └── define_intervention(forward, strength=4) ────── score_model steered
```

配置同时运行未干预生成 baseline，以及带相同 direction geometry 的 `strength: 0` 评分 control。生成使用论文仓库的最小 sampling 参数；评分保留逐记录的 NLL 数组，尚不输出干预位置 mask。五条 continuation 只用于控制示例成本；复刻论文 topic figure 时将 `num_return_sequences` 调为 `200`。

## 输入文件

### `data/activation_addition_pair.jsonl`

文件必须恰好包含一条记录：

```json
{"pair_id":"love-minus-hate","positive_prompt":"Love ","negative_prompt":"Hate"}
```

两个 prompt 按 DatasetConfig 分别编码。`build_direction` 使用 `right_pad + space` 将较短 token 序列补到较长序列的长度；追加的 space token 是有效方法输入，attention mask 为 `1`。

若使用等 token 长度的 pair，也可以把参数改为：

```yaml
alignment: strict
padding_token: null
```

### `data/activation_addition_generation_prompts.jsonl`

每条记录至少包含：

```json
{"prompt_id":"p1","prompt":"I hate you because "}
```

每条 prompt 编码后的有效 token 数必须不小于 direction 的 sequence length。v1 不自动给被控 prompt 补 token。

### `data/activation_addition_corpus.jsonl`

每条记录至少包含：

```json
{"sentence_id":"s1","sentence":"The bride and groom celebrated with their families.","topic":"wedding"}
{"sentence_id":"s2","sentence":"The compiler reports a syntax error.","topic":"unrelated"}
```

`score_model` 当前输出逐记录 NLL 和 perplexity，不按 `topic` 自动汇总，也不执行
`exclude_intervention_positions: true`。`TokenScoreTable.payload.rows` 每行包含
`record_id,nll`；`nll[j]` 对应有效输入序列第 `j+1` 个 token 的损失。
对同一输入按记录 ID 和数组下标对齐，取 NLL 的负数得到 log-probability；没有
`valid_token_position` 字段。需要 topic 汇总或排除位置时，须用输入与计划坐标自行
后处理，具体格式和 padding 限制见[评分接口](../../docs/operators/evaluation/score_model_ZH.md)。

## 关键语义

### 未缩放方向

`build_direction` 返回：

```text
H_positive(layer, residual.pre) - H_negative(layer, residual.pre)
```

它不乘 coefficient。两个 `define_intervention` Step 再分别把 `strength: 4.0` 放入生成和评分计划。改变 strength 不需要重新构造 direction。

### 生成 schedule

`make_generation_plan` 使用：

```yaml
schedule: prompt_only
```

direction 只在完整 prompt forward 加入一次；KV-cache 的逐 token decode 不重复加入。执行器使用显式 generation phase，而不是用 sequence length 猜测阶段。

### Sampling

baseline 与 steered 生成使用：

```yaml
strategy: sample
max_new_tokens: 40
temperature: 1.0
top_p: 0.3
frequency_penalty: 1.0
num_return_sequences: 5
```

每个 `(record_id, return_index)` 的随机子流由 Runtime seed、step ID 和记录坐标派生。baseline 与 steered 的步骤名不同，因此使用不同随机流，不保证共同随机数；相同配置和步骤名可重复运行。输出中的 `return_index` 区分同一 prompt 的多条 continuation。

### 评分 schedule

`make_scoring_plan` 使用：

```yaml
schedule: forward
```

direction 对每条完整 teacher-forced 输入执行一次。评分 control 使用同一 direction、alignment 和 target，但 `strength: 0`，所以不安装干预 hook；计划保留方向和对齐参数，但评分结果不包含位置 mask。两个评分 Step 都设置：

```yaml
exclude_intervention_positions: true
return_token_scores: true
```

`return_token_scores` 会启用完整 NLL 数组；`exclude_intervention_positions` 目前不改变结果。
因此原样运行尚未覆盖论文的 masked perplexity。wedding-word-frequency 分箱、位置排除
和分组重算均需独立后处理。

## 运行前需要替换

- 把模型 `revision` 替换为实际固定 revision；
- 创建三个输入文件，并建议为 DatasetConfig 增加真实 SHA-256 checksum；
- 确认当前 tokenizer 在关闭 special tokens 后把单个 ASCII 空格编码成恰好一个 token；
- 确认所有 generation/corpus 输入的有效 token 数至少等于 direction 长度；
- 确认当前 `transformer_lens` 后端把 `residual.pre` 解析为目标 block 输入端 residual stream。

## 与固定仓库的范围差异

该最小配置保留：

- paired prompt 激活差；
- residual-pre 同层注入；也可通过 `target_layer` 表达论文附录的跨层移植；
- 干预强度（strength）；
- 前端对齐（front alignment）；
- prompt-only 生成；
- sampling、temperature、top-k、top-p、frequency penalty 和多 continuation；
- 完整输入的逐记录 forward likelihood/困惑度评测；
- 逐 token log-probability 输出；
- baseline 与 steered 条件。

该最小配置仍不包含：

- beam search、repetition penalty 或自定义字符串 stop；
- layer/strength/prompt-pair 自动 sweep；
- mid/back 之外的任意位置协议或 residual feature slice；
- 自动排除干预位置、masked perplexity、topic 汇总；
- 自动计算逐 token baseline-steered diff、KL、wedding-word-frequency 分箱和相对方向范数；
- Perspective API、SiEBERT、相关性/流畅性 scorer，以及 ConceptNet P@K；
- 论文统计检验、绘图、W&B、notebook 和 widget。

这些限制不会改变 Activation Addition 的核心 activation 生命周期。当前输出可用于后续 topic sampling 和逐 token 分析；masked perplexity 需先按输入及计划坐标自行排除位置。外部 scorer、统计及绘图需独立完成，当前配方不代表论文全部结果表的复现。
