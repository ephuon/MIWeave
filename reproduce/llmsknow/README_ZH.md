# llmsknow

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `llmsknow.yaml`

固定数据划分下的正确性探针与采样答案选择实验，对应固定仓库提交 `bee3ec5787e72f09ec1603e50e9b64c41fbc6f23`。

```bash
mi validate reproduce/llmsknow/llmsknow.yaml --phase static
mi inspect reproduce/llmsknow/llmsknow.yaml --resolved
mi run reproduce/llmsknow/llmsknow.yaml
```

### 输入与版本

- 模型：`mistralai/Mistral-7B-Instruct-v0.2`；revision：`<replace-with-fixed-model-revision>`。
- `data.probe_records`：`../data/llmsknow_probe_records.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "candidate_id", "input": "prompt_and_answer", "correctness": "correctness", "answer_span": "answer_span", "split": "split", "question_id": "question_id", "sample_id": "sample_id", "valid_exact_answer": "valid_exact_answer"}`；revision `未填写`，checksum `sha256:<replace-with-probe-records-sha256>`。
- `data.probe_candidates`：`../data/llmsknow_probe_candidates.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "candidate_id", "input": "prompt_and_answer", "correctness": "correctness", "answer_span": "answer_span", "split": "split", "question_id": "question_id", "sample_id": "sample_id", "valid_exact_answer": "valid_exact_answer"}`；revision `未填写`，checksum `sha256:<replace-with-probe-candidates-sha256>`。

`probe_candidates` 必须是实际产生预测的评估记录子集，保留原始顺序与完整字段，
包括 `answer_span`，并使用与 `probe_records` 相同的字段和分组映射。
探针预测记录该子集的 fingerprint、ID 顺序和逐记录内容摘要；完整训练数据的
来源 fingerprint 另行保留。选择器严格检查预测数据域和候选数据一致，不能仅凭
相同 ID 接受文本、标签或跨度已经改变的候选。更换资源后须重新填写 checksum。

### 资源来源

- 方法与数据准备参考：[llmsknow](https://github.com/technion-cs-nlp/LLMsKnow.git)，commit `bee3ec5787e72f09ec1603e50e9b64c41fbc6f23`。
- LLMsKnow 使用的 Mistral 7B Instruct v0.2 固定模型快照：`mistralai/Mistral-7B-Instruct-v0.2`；固定 revision `63a8b081895390a26e140280378bc85ec8bce07a`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

完整 probe_records 使用 train/validation/test。probe_candidates 只保留实际预测域的 validation/test 记录，并保持内容、字段映射和原始顺序一致；correctness 为 0/1，sample_id 在问题内标识候选。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `probe_records`（`llmsknow.yaml`） | `candidate_id`: string 或 integer，文件内唯一<br>`prompt_and_answer`、`split`、`question_id`: string<br>`correctness`: integer，0/1<br>`answer_span`: [integer, integer]，半开 token 区间<br>`sample_id`: 非负 integer<br>`valid_exact_answer`: boolean |
| `probe_candidates`（`llmsknow.yaml`） | `candidate_id`: string 或 integer，文件内唯一<br>`prompt_and_answer`、`split`、`question_id`: string<br>`correctness`: integer，0/1<br>`answer_span`: [integer, integer]，半开 token 区间<br>`sample_id`: 非负 integer<br>`valid_exact_answer`: boolean |

`probe_records` 原始记录格式（`llmsknow.yaml`）：

<!-- data-format-example -->
```json
{"candidate_id":"example-1","prompt_and_answer":"The Eiffel Tower is located in","correctness":1,"answer_span":[0,1],"split":"validation","question_id":"question-1","sample_id":0,"valid_exact_answer":true}
```

`probe_candidates` 原始记录格式（`llmsknow.yaml`）：

<!-- data-format-example -->
```json
{"candidate_id":"example-1","prompt_and_answer":"The Eiffel Tower is located in","correctness":1,"answer_span":[0,1],"split":"validation","question_id":"question-1","sample_id":0,"valid_exact_answer":true}
```
