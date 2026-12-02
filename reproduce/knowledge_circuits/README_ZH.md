# knowledge_circuits

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `knowledge_circuits.yaml`

组件级 ACDC 知识电路实验，对应固定仓库提交 `7bfad6a9f10ef13e26f28f7f2ea7873e08015abd`。

```bash
mi validate reproduce/knowledge_circuits/knowledge_circuits.yaml --phase static
mi inspect reproduce/knowledge_circuits/knowledge_circuits.yaml --resolved
mi run reproduce/knowledge_circuits/knowledge_circuits.yaml
```

### 输入与版本

- 模型：`gpt2-medium`；revision：`<replace-with-fixed-model-revision>`。
- `data.validation_pairs`：`../data/knowledge_circuits_country_capital_validation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "clean": "clean_sequence", "corrupted": "shuffled_sequence", "target_span": "answer_span", "target_token": "target_token", "relation": "relation", "template_id": "template_id"}`；revision `未填写`，checksum `sha256:<replace-with-validation-pairs-sha256>`。
- `assets.match_nll_scorer`：`../assets/knowledge_match_nll_scorer.json`；格式 `CircuitScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-scorer-sha256>`。

### 资源来源

- 方法与数据准备参考：[knowledge_circuits](https://github.com/zjunlp/KnowledgeCircuits.git)，commit `7bfad6a9f10ef13e26f28f7f2ea7873e08015abd`。
- Knowledge Circuits 使用的 OpenAI GPT-2 Medium 固定模型快照：`openai-community/gpt2-medium`；固定 revision `6dcaa7a952f72f9298047fd5137cd6e4f05f41da`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

clean/shuffled 序列须包含实际被计分的单 token 答案，answer_span 在两侧坐标一致。已有 prompt-only 文件可用下方 --append-target 转换；资产格式见 ACDC 算子页。

现有准备脚本的输入前提、输出和覆盖范围见本页“数据准备”；未被脚本覆盖的数据仍需手工准备。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `validation_pairs`（`knowledge_circuits.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`clean_sequence`、`shuffled_sequence`、`relation`、`template_id`: string<br>`answer_span`: [integer, integer]，半开 token 区间<br>`target_token`: string，本配方要求对应单个 token |

`validation_pairs` 原始记录格式（`knowledge_circuits.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","clean_sequence":"The Eiffel Tower is in Paris","shuffled_sequence":"The Eiffel Tower is near Paris","answer_span":[5,6],"target_token":" Paris","relation":"located_in","template_id":"template-1"}
```

## 数据准备

`prepare_data.py` 将已有的问题序列转换为包含给定答案的独立新数据，
供明确需要这种输入的实验使用。它不是下载完整论文数据的程序。
从本仓库根目录运行：

```bash
python -m reproduce.knowledge_circuits.prepare_data --append-target --input /path/to/prompt-only.jsonl --output /path/to/with-answers.jsonl --tokenizer /path/to/tokenizer --revision FIXED_REVISION
```

输入记录包含 `clean_sequence`、`shuffled_sequence` 和 `target_token`。
程序在两条序列末尾加入给定答案，并计算新答案位置；答案必须恰好对应一个编码单元，
两条序列的答案位置必须一致。输出必须与输入为不同路径，请为输出选择尚不存在的文件。
按程序打印的路径与新 checksum 更新 YAML，并设置 `tokenization.special_tokens: none`。
准备和运行时使用同一版本的文字编码文件；这种转换后的数据不能代替原论文数据。
