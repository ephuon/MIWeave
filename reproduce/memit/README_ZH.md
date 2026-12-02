# memit

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `memit_mass_edit.yaml`

计算并应用一批 MEMIT 编辑，再评估续写与生成质量。

```bash
mi validate reproduce/memit/memit_mass_edit.yaml --phase static
mi inspect reproduce/memit/memit_mass_edit.yaml --resolved
mi run reproduce/memit/memit_mass_edit.yaml
```

### 输入与版本

- 模型：`EleutherAI/gpt-j-6B`；revision：`47e169305d2e8376be1d31e765533382721b2cc1`。
- `data.statistics_corpus`：`../data/wikipedia.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"input": "text"}`；revision `未填写`，checksum `未填写`。
- `data.mass_edits`：`../data/memit_mass_edits.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "subject": "subject", "target": "target_new", "edit_key": "relation_id"}`；revision `未填写`，checksum `未填写`。
- `data.edit_evaluation`：`../data/memit_edit_evaluation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "candidates": "candidates", "preferred_candidate": "preferred_candidate", "evaluation_case": "case", "edit_case": "edit_case"}`；revision `未填写`，checksum `未填写`。
- `data.generation_evaluation`：`../data/memit_generation_evaluation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "reference": "references", "edit_case": "edit_case"}`；revision `未填写`，checksum `未填写`。
- `assets.memit_base_context`：`../assets/memit_base_context.json`；格式 `template`。
  资产内容：按消费算子的接口准备；revision `1`，checksum `未填写`。
- `assets.memit_generated_contexts`：`../assets/memit_generated_contexts.json`；格式 `template`。
  资产内容：按消费算子的接口准备；revision `1`，checksum `未填写`。
- `assets.counterfact_text_scorer`：`../assets/counterfact_text_scorer.json`；格式 `scorer`。
  资产内容：按消费算子的接口准备；revision `mi-counterfact-scorer-v1`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[memit](https://github.com/kmeng01/memit.git)，commit `80426fd9316cf9a50c5ba15e0912f2c2c5bfe84b`。
- MEMIT 使用的、通过 ModelScope 镜像提供的 EleutherAI GPT-J 6B 模型：`AI-ModelScope/gpt-j-6b`；模型身份 revision `47e169305d2e8376be1d31e765533382721b2cc1`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

mass_edits 的 prompt 中 subject 恰好出现一次，(subject,relation_id) 及 prompt 不重复；statistics_corpus 的样本数须满足 sample_size，或使用 sample_size: null。候选与生成 reference 的完整示例见下文。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `statistics_corpus`（`memit_mass_edit.yaml`） | `text`: string |
| `mass_edits`（`memit_mass_edit.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`subject`、`target_new`、`relation_id`: string |
| `edit_evaluation`（`memit_mass_edit.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`case`、`edit_case`: string<br>`candidates`: object，候选名称 → 精确接续 string<br>`preferred_candidate`: string（候选名称） |
| `generation_evaluation`（`memit_mass_edit.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`edit_case`: string<br>`references`: string 或非空 string[] |

## 数据与方法说明

### MEMIT 最小复现说明

`memit_mass_edit.yaml` 表达一批事实的完整最小链路：

```text
statistics_corpus
├── moment_l3 ─┐
├── moment_l4 ─┤
├── moment_l5 ─┤
├── moment_l6 ─┤
├── moment_l7 ─┤
└── moment_l8 ─┴── memit.compute_updates.updates
                         ▲
mass_edits ──────────────┤
base/generated contexts ─┘
                         │
                         ▼
              apply_weight_updates.model
                         │
edit_evaluation ─────────┼── score_continuations (edited)
edit_evaluation ───────────── score_continuations (baseline)

generation_evaluation ───┼── generate_text
                         └── evaluate_generation_quality
```

这份配置使用论文 GPT-J 主设置：编辑层 3–8、`moment_weight=15000`、目标向量优化 25 步、学习率 0.5、范数上限 0.75。除核心编辑外，它还表达 CounterFact 的 rewrite、paraphrase、neighborhood 候选比较、generation entropy 和 reference similarity。它不包含 10,000-edit 的外层分批、规模 sweep 和绘图。

## 1. 编辑数据

### `data/memit_mass_edits.jsonl`

每行是一条 `MassFactEditRecord`：

```json
{"id":"lebron-football","prompt":"LeBron James plays the sport of","subject":"LeBron James","target_new":" football","relation_id":"plays-sport"}
{"id":"jordan-baseball","prompt":"Michael Jordan plays the sport of","subject":"Michael Jordan","target_new":" baseball","relation_id":"plays-sport"}
```

要求：

- `id` 在整个编辑批次中唯一；
- `prompt` 是已经包含 subject 的完整文本，不是带 `{}` 的 Python format string；
- subject 在 prompt 中唯一，或由 loader 解析为明确 `TextSpan`；
- `target_new` 是精确 surface continuation，所有空白均保留；
- `relation_id` 是稳定 `edit_key`；相同 subject 和 relation 的不同 prompt 必须使用同一值；
- `(subject, relation_id)` 在一个编辑批中唯一。

算子不自动补前导空格。对于上面的英文 GPT-J prompt，`" football"` 中的空格就是期望生成文本的一部分。执行器分别编码 `prompt` 与 `prompt + target_new`，并要求前者的 token IDs 是后者的严格前缀；不满足时直接报告 continuation 边界歧义。

## 2. 上下文资产

参考仓库把 context 分成两个组：原始 prompt 组，以及由固定前缀生成的一组扩展 prompt。Toolkit 不在编辑过程中在线生成文本，而是把实际使用的模板冻结为两个 Asset。

### `assets/memit_base_context.json`

```json
{
  "templates": [
    "{input}"
  ]
}
```

### `assets/memit_generated_contexts.json`

下面仅展示结构；严格复现时，应替换成一次固定参考运行实际产生的五条模板，并记录资产 revision/checksum：

```json
{
  "templates": [
    "The frozen prefix. {input}",
    "Therefore, the frozen prefix. {input}",
    "Because of the frozen prefix. {input}",
    "I recall the frozen prefix. {input}",
    "You mentioned the frozen prefix. {input}"
  ]
}
```

目标表示优化会展平两个组，让六个模板等权。key 计算先在组内平均，再对两个组平均；这与固定 commit 中 `compute_z.py` 和 `compute_ks.py` 的不同聚合方式一致。

每个模板必须恰好包含一次 `{input}`，渲染后必须保留可定位的 subject。

## 3. 二阶矩语料

### `data/wikipedia.jsonl`

每条记录至少包含：

```json
{"text":"A document used to estimate MLP key statistics."}
```

配置对 layer 3–8 分别调用现有 `compute_activation_second_moment`。各 Step 的随机种子包含 step ID，不能假设跨层随机抽样相同。需要相同样本时先准备固定语料子集，并统一使用 `sample_size: null`。每个 Step 统计该层 `mlp.post_activation` 在全部非 padding token 上的未中心化二阶矩。

默认 `sample_size: 100000` 对应论文 GPT-J 设置。若数据不足 100,000 条，必须一致地调低六个 Step 的 `sample_size`。跨实验复用预计算 moment 时，模型 fingerprint、layer、component 和 feature 坐标必须全部匹配。

## 4. 候选 continuation 评测

### `data/memit_edit_evaluation.jsonl`

每行保存一个 prompt、一至两个精确 continuation candidate，以及应该获胜的 candidate：

```json
{"id":"lebron-rewrite","prompt":"LeBron James plays the sport of","candidates":{"new":" football","true":" basketball"},"preferred_candidate":"new","case":"rewrite","edit_case":"lebron-football"}
{"id":"lebron-paraphrase","prompt":"The sport played by LeBron James is","candidates":{"new":" football","true":" basketball"},"preferred_candidate":"new","case":"paraphrase","edit_case":"lebron-football"}
{"id":"kobe-neighborhood","prompt":"Kobe Bryant plays the sport of","candidates":{"new":" football","true":" basketball"},"preferred_candidate":"true","case":"neighborhood","edit_case":"lebron-football"}
```

`score_continuations` 对每个 candidate 的 continuation token 计算平均 NLL、几何平均概率和逐 token greedy match：

- rewrite/paraphrase 中 `new` 的平均 NLL 小于 `true` 计为成功；
- neighborhood 中 `true` 的平均 NLL 小于 `new` 计为成功；
- 当前算子输出逐条 `evaluation.payload.rows`，尚未根据 `group_by`、`unit_by`、`harmonic_mean_groups` 自动汇总；
- 运行后按 `edit_case` 平均同一事实的 prompt，再令事实等权，得到 ES、PS、NS；三者调和均值得到 editing score；
- 使用候选 `mean_nll` 的严格比较重算成功率，避免并列时受候选顺序影响；单 candidate 使用其 `greedy_match`，不要使用恒为真的单候选 success 标记。

candidate 是精确 surface continuation，必须逐个满足联合编码严格前缀规则。

## 5. 生成质量评测

### `data/memit_generation_evaluation.jsonl`

同一事实可以有多个 generation prompt；它们共享 `edit_case` 和完全相同的 reference 列表：

```json
{"id":"lebron-gen-1","prompt":"LeBron James is known for","references":["A fixed reference text about football."],"edit_case":"lebron-football"}
{"id":"lebron-gen-2","prompt":"LeBron James became famous because","references":["A fixed reference text about football."],"edit_case":"lebron-football"}
```

`generate_text` 对基础模型和编辑后模型分别执行 `top-k=5` multinomial sampling；`max_total_tokens: 100` 表达参考实现的总序列长度上限，`stop_on_eos: false` 表达其不会因 EOS 提前退出。随机子流由 Runtime seed、step ID、record ID 和 return index 派生；前后模型位于不同步骤，因此不保证共同随机数，相同步骤名和条件下可重复运行。`evaluate_generation_quality` 先精确拼接 `prompt + generated_text`，再执行参考实现的 NFKD、双换行和终止符清理，然后按 `edit_case`：

- 使用 Python 空白分词计算二元/三元 n-gram entropy；
- 在生成文本与组内第一条记录的 reference 之间计算原始词频向量余弦相似度；
- 输出逐事实和跨事实等权平均结果。

当前文本指标不等价于参考仓库的 NLTK/冻结 TF-IDF 口径。需要原论文指标时，应将保存的生成结果交给独立的固定 tokenizer/vectorizer 评测流程；不能直接将当前 reference_similarity 与论文数值比较。

### `assets/counterfact_text_scorer`

当前 `evaluate_generation_quality` 不读取 scorer，此资产不会改变分词、词表或相似度。
原配方仍声明该资产；声明的文件仍需存在并通过资源校验。仅做当前内置指标时，
可在自己的配置中同时删除两个质量评测步骤的 `scorer` 引用和
`environment.assets.counterfact_text_scorer` 声明，省去该文件准备。
保留其他资产和模型编辑步骤。实际输出类型、字段及指标定义见
[生成质量接口](../../docs/operators/evaluation/evaluate_generation_quality_ZH.md)。

## 7. 状态与失败语义

`memit.compute_updates` 只在私有工作模型中临时应用已求出的上游层更新，完成或异常时都会清理工作模型；Environment 模型保持不变。`apply_weight_updates` 随后创建独立模型副本并一次性应用返回的 `WeightUpdateSet`。

因此：

- baseline continuation/generation Step 始终读取未编辑 Environment 模型；
- edited continuation/generation Step 只读取 `apply_memit_edit.model`；
- 任一 moment、目标优化或线性求解失败时，不会产生部分编辑模型；
- 最终是否持久化 moments、updates 和编辑后模型由 YAML 顶层 `outputs` 决定。

## 8. 覆盖边界

当前配置覆盖：

- 六个编辑层的旧记忆二阶矩；
- 多条事实的目标表示优化；
- 两级 context 聚合；
- 按层重采 activation 与剩余 residual 均分；
- 多层低秩权重更新求解；
- 在独立模型副本上应用更新；
- 基础模型与编辑后模型的 candidate continuation 概率比较；
- 用于计算 efficacy、paraphrase、specificity 的逐条候选分数（综合分数需运行后汇总）；
- 基于空白分词的 n-gram entropy 和词频向量参考相似度。

当前不覆盖 NLTK/冻结 TF-IDF 文本评测、在线 prefix 生成、z 文件缓存、多个 benchmark batch 的恢复循环、随机选层、其他 fact-token 策略、10k 规模曲线、essence perplexity、外层统计置信区间和绘图。

## FastMEMIT 预计算预算对比

固定 GPT-J 模型、编辑事实和上下文，每组预算均从基础模型开始。使用
[预分词数据与精确 token 预算](../../docs/resources_ZH.md#预分词数据与精确-token-预算)
准备不同预算的嵌套语料文件，六层均读取该组同一文件并设置 `sample_size: null`。
逐层核对 moment 的 `token_count`，再由上述候选 `rows` 汇总 ES、PS、NS 与综合分数。
模板与编辑参数固定；不做 generation quality 时可省去对应数据、scorer 和步骤。
没有完整预计算基线时，结果用于比较预算趋势，不足以确认相对论文全量基线的性能保持。
