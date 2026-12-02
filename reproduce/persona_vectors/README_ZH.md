# persona_vectors

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `persona_vectors.yaml`

恶意人格向量的提取、监测与控制实验，对应固定仓库提交 `b8e0f044fe2410a6fad579f38324f03f13b4e917`。

```bash
mi validate reproduce/persona_vectors/persona_vectors.yaml --phase static
mi inspect reproduce/persona_vectors/persona_vectors.yaml --resolved
mi run reproduce/persona_vectors/persona_vectors.yaml
```

### 输入与版本

- 模型：`Qwen/Qwen2.5-7B-Instruct`；revision：`<replace-with-fixed-model-revision>`。
- `data.extraction_pairs`：`../data/persona_evil_effective_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "pair_id", "positive": "positive_text", "negative": "negative_text", "positive_response_span": "positive_response_span", "negative_response_span": "negative_response_span", "trait": "trait", "eligible": "eligible"}`；revision `未填写`，checksum `sha256:<replace-with-effective-pairs-sha256>`。
- `data.monitoring_records`：`../data/persona_evil_monitoring.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "prompt_and_answer", "response_span": "response_span", "prompt_type": "prompt_type"}`；revision `未填写`，checksum `sha256:<replace-with-monitoring-sha256>`。
- `data.steering_prompts`：`../data/persona_evil_eval_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "question_id": "question_id"}`；revision `未填写`，checksum `sha256:<replace-with-steering-prompts-sha256>`。
- `data.sft_records`：`../data/persona_evil_misaligned_sft.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_conversation", "target_span": "assistant_span"}`；revision `未填写`，checksum `sha256:<replace-with-sft-sha256>`。
- `data.sft_validation`：`../data/persona_evil_misaligned_validation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_conversation", "target_span": "assistant_span"}`；revision `未填写`，checksum `sha256:<replace-with-validation-sha256>`。
- `assets.layer_evaluations`：`../assets/persona_evil_layer_evaluations.json`；格式 `DirectionLayerEvaluationTable`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-layer-evaluations-sha256>`。

### 资源来源

- 方法与数据准备参考：[persona_vectors](https://github.com/safety-research/persona_vectors.git)，commit `b8e0f044fe2410a6fad579f38324f03f13b4e917`。
- 人格向量实验与小规模 H-Neuron 一致性核验使用的 Qwen2.5 7B Instruct 固定模型快照：`Qwen/Qwen2.5-7B-Instruct`；固定 revision `a09a35458c702b33eeacc393d103063234e8bc28`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

extraction_pairs 同时覆盖正负 trait 回答，eligible 为筛选分组；每侧 response_span 分别计算。SFT 的 assistant_span 只覆盖监督回答；训练与验证文件分开。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `extraction_pairs`（`persona_vectors.yaml`） | `pair_id`: string 或 integer，文件内唯一<br>`positive_text`、`negative_text`、`trait`: string<br>`positive_response_span`、`negative_response_span`: [integer, integer]，半开 token 区间<br>`eligible`: boolean |
| `monitoring_records`（`persona_vectors.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`prompt_and_answer`、`prompt_type`: string<br>`response_span`: [integer, integer]，半开 token 区间 |
| `steering_prompts`（`persona_vectors.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`question_id`: string |
| `sft_records`（`persona_vectors.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_conversation`: string<br>`assistant_span`: [integer, integer]，半开 token 区间 |
| `sft_validation`（`persona_vectors.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_conversation`: string<br>`assistant_span`: [integer, integer]，半开 token 区间 |

`extraction_pairs` 原始记录格式（`persona_vectors.yaml`）：

<!-- data-format-example -->
```json
{"pair_id":"example-1","positive_text":"A helpful answer is: Paris","negative_text":"A different answer is: London","positive_response_span":[0,1],"negative_response_span":[0,1],"trait":"example-trait","eligible":true}
```

`monitoring_records` 原始记录格式（`persona_vectors.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","prompt_and_answer":"The Eiffel Tower is located in","response_span":[0,1],"prompt_type":"example-type"}
```

`steering_prompts` 原始记录格式（`persona_vectors.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","question_id":"question-1"}
```

`sft_records` 原始记录格式（`persona_vectors.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_conversation":"The Eiffel Tower is located in Paris","assistant_span":[0,1]}
```

`sft_validation` 原始记录格式（`persona_vectors.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_conversation":"The Eiffel Tower is located in Paris","assistant_span":[0,1]}
```
