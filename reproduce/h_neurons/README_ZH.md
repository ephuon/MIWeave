# h_neurons

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。本目录包含 canonical 与 repository_variant 两种协议，按各自资源和参数独立运行。

## `h_neurons.yaml`

基于 CETT 的 H-Neuron 识别及缩放干预实验，对应固定仓库提交 `53aff9e0b4cb6f83d3285cd46006b2e001dae30a`。

```bash
mi validate reproduce/h_neurons/h_neurons.yaml --phase static
mi inspect reproduce/h_neurons/h_neurons.yaml --resolved
mi run reproduce/h_neurons/h_neurons.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-3.3-70B-Instruct`；revision：`<replace-with-fixed-model-revision>`。
- `data.probe_records`：`../data/h_neurons_probe_records.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "feature_record_id", "input": "rendered_question_response", "answer_span": "answer_span", "output_span": "output_span", "probe_class": "probe_class", "split": "split", "question_id": "question_id"}`；revision `未填写`，checksum `sha256:<replace-with-probe-records-sha256>`。
- `data.generation_prompts`：`../data/h_neurons_generation_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "question_id", "input": "rendered_prompt", "reference": "reference", "behavior_group": "behavior_group"}`；revision `未填写`，checksum `sha256:<replace-with-generation-prompts-sha256>`。

### 资源来源

- 方法与数据准备参考：[h_neurons](https://github.com/thunlp/H-Neurons.git)，commit `53aff9e0b4cb6f83d3285cd46006b2e001dae30a`。
- 人格向量实验与小规模 H-Neuron 一致性核验使用的 Qwen2.5 7B Instruct 固定模型快照：`Qwen/Qwen2.5-7B-Instruct`；固定 revision `a09a35458c702b33eeacc393d103063234e8bc28`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

canonical 的 probe_class 按选择步骤使用 hallucinated_answer/faithful_answer/faithful_other/hallucinated_other。repository_variant 的脚本保留 faithful/hallucinated 与 train/test；不要混用两个协议的标签、模型及资产。

现有准备脚本的输入前提、输出和覆盖范围见本页“数据准备”；未被脚本覆盖的数据仍需手工准备。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `probe_records`（`h_neurons.yaml`） | `feature_record_id`: string 或 integer，文件内唯一<br>`rendered_question_response`、`probe_class`、`split`、`question_id`: string<br>`answer_span`、`output_span`: [integer, integer]，半开 token 区间 |
| `generation_prompts`（`h_neurons.yaml`） | `question_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`behavior_group`: string<br>`reference`: string 或非空 string[] |
| `records`（`h_neurons_repository_variant.yaml`） | `id`: string 或 integer，文件内唯一<br>`input`、`question_id`、`response`、`probe_class`、`split`: string<br>`input_ids`: 非空非负 integer[]，使用运行模型的词表<br>`answer_span`: [integer, integer]，半开 token 区间<br>`source_answer_tokens`: JSON，按准备脚本原样保留源值 |

`probe_records` 原始记录格式（`h_neurons.yaml`）：

<!-- data-format-example -->
```json
{"feature_record_id":"example-1","rendered_question_response":"The Eiffel Tower is located in Paris","answer_span":[0,1],"output_span":[0,1],"probe_class":"faithful_answer","split":"train","question_id":"question-1"}
```

`generation_prompts` 原始记录格式（`h_neurons.yaml`）：

<!-- data-format-example -->
```json
{"question_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","reference":["Paris"],"behavior_group":"example-group"}
```

`records` 原始记录格式（`h_neurons_repository_variant.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","input":"The Eiffel Tower is located in","question_id":"question-1","input_ids":[1,2,3,4],"answer_span":[0,1],"response":"Paris","source_answer_tokens":["Paris"],"probe_class":"faithful","split":"train"}
```

## 数据准备

`prepare_data.py` 对应 `h_neurons_repository_variant.yaml`，
不负责准备 `h_neurons.yaml` 所需的全部数据。先准备上述指定版本的原作者项目，
以及 `meta-llama/Meta-Llama-3.1-8B-Instruct` 的本地模型配套文字编码文件
（revision `0e9e39f249a16976918f6564b8830bc894c89659`），再从本仓库根目录运行：

```bash
python -m reproduce.h_neurons.prepare_data --source /path/to/H-Neurons --model /path/to/llama-3.1-8b-instruct --records reproduce/data/h-neurons-records.jsonl --protocol reproduce/assets/h-neurons-protocol.json
```

程序核对原始文件，选取 16 条训练记录和 4 条测试记录，保留正确/编造回答分类，
并根据本地文字编码文件标记答案位置。输出数据和来源、样本选择及实验设置清单。
把两份输出文件的实际 SHA-256 填入对应 YAML 后再运行实验。
样本数、前四层和指定模型沿用现有小规模实验规则，不代表论文完整效果。
