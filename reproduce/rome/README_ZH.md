# rome

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `rome_causal_tracing.yaml`

通过破坏主体表示并恢复干净状态，定位事实回忆的因果作用位置。

```bash
mi validate reproduce/rome/rome_causal_tracing.yaml --phase static
mi inspect reproduce/rome/rome_causal_tracing.yaml --resolved
mi run reproduce/rome/rome_causal_tracing.yaml
```

### 输入与版本

- 模型：`gpt2-xl`；revision：`15ea56dee5df4983c59b2538573817e1667135e2`。
- `data.known_facts`：`../data/known_facts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "subject": "subject", "target": "target"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 模型来源 `gpt2-xl`；使用配置所列固定 revision。数据按本页字段约定准备，来源与版本需自行记录。

## `rome_single_edit.yaml`

计算并应用一次 ROME 秩一编辑，再评估改写、释义和邻近事实提示的续写。

```bash
mi validate reproduce/rome/rome_single_edit.yaml --phase static
mi inspect reproduce/rome/rome_single_edit.yaml --resolved
mi run reproduce/rome/rome_single_edit.yaml
```

### 输入与版本

- 模型：`gpt2-xl`；revision：`15ea56dee5df4983c59b2538573817e1667135e2`。
- `data.single_edit`：`../data/rome_single_edit.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "subject": "subject", "target": "target_new"}`；revision `未填写`，checksum `未填写`。
- `data.edit_evaluation`：`../data/rome_edit_evaluation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "candidates": "candidates", "preferred_index": "preferred_index", "evaluation_case": "case"}`；revision `未填写`，checksum `未填写`。
- `assets.rome_moment`：`../assets/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz`；格式 `ActivationSecondMoment`。
  资产内容：按消费算子的接口准备；revision `15ea56dee5df4983c59b2538573817e1667135e2`，checksum `未填写`。
- `assets.rome_contexts`：`../assets/rome_contexts.json`；格式 `template`。
  资产内容：按消费算子的接口准备；revision `2`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[rome](https://github.com/kmeng01/rome.git)，commit `0874014cd9837e4365f3e6f3c71400ef11509e04`。
- 通过 Transformers 加载的 OpenAI GPT-2 XL 模型快照：`openai-community/gpt2-xl`；固定 revision `15ea56dee5df4983c59b2538573817e1667135e2`。
- ROME 官方提供的 GPT-2 XL 第 17 层、基于 100,000 个 Wikipedia 样本的二阶矩统计：`https://rome.baulab.info/data/stats/gpt2-xl/wikipedia_stats/transformer.h.17.mlp.c_proj_float32_mom2_100000.npz`；固定 revision `15ea56dee5df4983c59b2538573817e1667135e2`；SHA-256 `376f29d29b05fed1f5c48daa47b40edb87a239ec817a51bfe4cf68659749bc78`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

single_edit 恰好一条事实，prompt 中 subject 恰好出现一次。候选的 preferred_index 为 0 起始；二阶矩和模板资产须按相应编辑接口准备。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `known_facts`（`rome_causal_tracing.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`subject`、`target`: string |
| `single_edit`（`rome_single_edit.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`subject`、`target_new`: string |
| `edit_evaluation`（`rome_single_edit.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`case`: string<br>`candidates`: 非空 string[]；候选保留接续空格<br>`preferred_index`: integer，0 起始 |

## 数据格式补充

执行前需要准备下列文件。

### `data/rome_single_edit.jsonl`

解析后必须恰好包含一条记录：

```json
{"id":"lebron-football","prompt":"LeBron James plays the sport of","subject":"LeBron James","target_new":" football"}
```

`target_new` 是精确 surface continuation，前导空格属于目标文本本身。`rome.compute_update` 不自动补空格；它分别编码 `prompt` 与 `prompt + target_new`，并要求前者 token IDs 是后者的严格前缀。

### `data/rome_edit_evaluation.jsonl`

`score_continuations` 对同一 prompt 下的精确 surface candidates 做条件评分：

```json
{"id":"rewrite","prompt":"LeBron James plays the sport of","candidates":[" football"," basketball"],"preferred_index":0,"case":"rewrite"}
{"id":"paraphrase","prompt":"The sport played by LeBron James is","candidates":[" football"," basketball"],"preferred_index":0,"case":"paraphrase"}
{"id":"neighborhood","prompt":"Michael Jordan plays the sport of","candidates":[" basketball"," football"],"preferred_index":0,"case":"neighborhood"}
```

YAML 按 `evaluation_case` 分组，baseline 和 edited model 分别返回候选
continuation 的条件 NLL、几何平均概率和 preferred-candidate success。该配置
覆盖 efficacy/generalization/specificity 的核心条件比较；完整 benchmark 的
generation fluency、基线矩阵和置信区间仍需后续论文级运行。

### `data/wikipedia.jsonl`

每条记录至少包含：

```json
{"text":"A document used to estimate MLP key statistics."}
```

默认配置无放回抽取 100000 条记录，并使用其中全部非 padding token 计算 layer 17 `mlp.post_activation` 的未中心化二阶矩。数据少于 100000 条时必须相应调低 `sample_size`。

### `data/known_facts.jsonl`

每条记录必须是模型已经知道的事实；target 作为 prompt continuation 编码后必须恰好为一个 token，并等于模型 clean greedy prediction：

```json
{"id":"space-needle","prompt":"The Space Needle is in downtown","subject":"Space Needle","target":" Seattle"}
```

### `assets/rome_contexts.json`

资产结构为：

```json
{
  "templates": [
    "{}",
    "Therefore. {}",
    "Because of this. {}"
  ]
}
```

官方 ROME 资产中每个模板必须恰好包含一次 `{}`。Toolkit 也兼容
`{input}`，固定资源文件保留来源格式。不得在编辑过程中重新
随机生成 context templates。
