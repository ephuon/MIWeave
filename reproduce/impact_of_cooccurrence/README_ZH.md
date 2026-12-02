# impact_of_cooccurrence

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。本目录包含 canonical 与 repository_variant 两种协议，按各自资源和参数独立运行。

## `impact_of_cooccurrence.yaml`

显式的共现与事实正确性分析，对应固定仓库提交 `23ddb2cc6e9ec75a9f9e6cd70e37a71452ed7154`。

```bash
mi validate reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml --phase static
mi inspect reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml --resolved
mi run reproduce/impact_of_cooccurrence/impact_of_cooccurrence.yaml
```

### 输入与版本

- 模型：`EleutherAI/gpt-neo-125m`；revision：`<replace-with-fixed-model-revision>`。
- `data.fact_statistics`：`../data/lama_trex_fact_statistics.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "uid", "relation": "relation", "model": "model", "correct": "correct", "subject_count": "subject_count", "object_count": "object_count", "joint_count": "joint_count", "conditional_probability": "conditional_probability", "counts_available": "counts_available"}`；revision `未填写`，checksum `sha256:<replace-with-fact-statistics-sha256>`。
- `assets.cooccurrence_provenance`：`../assets/cooccurrence_manifest.json`；格式 `manifest`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-corpus-entity-matrix-manifest-sha256>`。

### 资源来源

- 方法与数据准备参考：[impact_of_cooccurrence](https://github.com/CheongWoong/impact_of_cooccurrence.git)，commit `23ddb2cc6e9ec75a9f9e6cd70e37a71452ed7154`。
- 共现实验中用于固定模型身份的 EleutherAI GPT-Neo 125M 模型快照：`EleutherAI/gpt-neo-125m`；固定 revision `21def0189f5705e2521767faed922f1f15e7d7db`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

canonical 统计表的字段映射当前没有 input，但通用数据加载器要求规范 input。使用自己的配置时增加 fields.input: input，并在原始记录提供说明文本；该文本不参与分箱。计数先从真实语料统计，不能从本页示例推导；repository_variant 改用下方脚本的原始事实和语料输出。

现有准备脚本的输入前提、输出和覆盖范围见本页“数据准备”；未被脚本覆盖的数据仍需手工准备。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `fact_statistics`（`impact_of_cooccurrence.yaml`） | `uid`: string 或 integer，文件内唯一<br>`relation`、`model`: string<br>`correct`: integer，0/1<br>`subject_count`、`object_count`、`joint_count`: 非负 integer<br>`conditional_probability`: number，有限且在 [0,1]<br>`counts_available`: boolean<br>`input`: string；在自己的配置中补充 input 映射 |
| `facts`（`impact_of_cooccurrence_repository_variant.yaml`） | `uid`、`truncated_input`、`output`、`subj`、`rel_id`: string<br>`source_index`: 非负 integer |
| `all_facts`（`impact_of_cooccurrence_repository_variant.yaml`） | `uid`、`truncated_input`、`output`、`subj`、`rel_id`: string |
| `corpus`（`impact_of_cooccurrence_repository_variant.yaml`） | `id`: string 或 integer，文件内唯一<br>`text`: string<br>`source_row`: 非负 integer |

`fact_statistics` 原始记录格式（`impact_of_cooccurrence.yaml`）：

<!-- data-format-example -->
```json
{"uid":"example-1","relation":"located_in","model":"example-model","correct":1,"subject_count":10,"object_count":20,"joint_count":2,"conditional_probability":0.2,"counts_available":true,"input":"Precomputed factual co-occurrence statistics"}
```

`facts` 原始记录格式（`impact_of_cooccurrence_repository_variant.yaml`）：

<!-- data-format-example -->
```json
{"uid":"example-1","truncated_input":"The Eiffel Tower is located in","output":"Paris","source_index":0,"subj":"Eiffel Tower","rel_id":"located_in"}
```

`all_facts` 原始记录格式（`impact_of_cooccurrence_repository_variant.yaml`）：

<!-- data-format-example -->
```json
{"uid":"example-1","truncated_input":"The Eiffel Tower is located in","output":"Paris","subj":"Eiffel Tower","rel_id":"located_in"}
```

`corpus` 原始记录格式（`impact_of_cooccurrence_repository_variant.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","text":"The Eiffel Tower is located in Paris","source_row":0}
```

## 数据准备

`prepare_data.py` 对应 `impact_of_cooccurrence_repository_variant.yaml`。
先准备指定来源的 Knowledge Probing 和 Impact of Co-occurrence 项目、
本地 `EleutherAI/gpt-neo-125m` 模型配套文字编码文件，以及固定 WikiText 数据文件。
从本仓库根目录运行：

```bash
python -m reproduce.impact_of_cooccurrence.prepare_data --knowledge-probing /path/to/knowledge-probing --impact-source /path/to/impact_of_cooccurrence --model /path/to/gpt-neo-125m --wikitext-parquet /path/to/train.parquet --output-dir /path/to/cooccurrence-data
```

程序检查固定来源文件的内容，默认选取 256 条事实和 10000 条非空语料记录，
导出选取的事实、完整事实、语料和 `protocol-manifest.json`。
可通过 `--fact-count`、`--document-count`、`--max-length` 显式调整准备范围；
需与实验使用的清单和设置保持一致。完整参数见 `--help`。
将实际输出路径与文件 SHA-256 填入对应 YAML；程序不改写配置或运行实验。
Parquet 转换使用安装 toolkit 时已包含的 PyArrow。
