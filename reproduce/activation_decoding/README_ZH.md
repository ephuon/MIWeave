# activation_decoding

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `activation_decoding.yaml`

基于提示轴熵约束的解码实验，对应固定仓库提交 `8ed77567544809dfdbd5e9805e68df18ee47b7a7`。

```bash
mi validate reproduce/activation_decoding/activation_decoding.yaml --phase static
mi inspect reproduce/activation_decoding/activation_decoding.yaml --resolved
mi run reproduce/activation_decoding/activation_decoding.yaml
```

### 输入与版本

- 模型：`daryl149/llama-2-7b-chat-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.questions`：`../data/knowledge_questions.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "benchmark": "benchmark", "references": "answers"}`；revision `未填写`，checksum `sha256:<replace-with-questions-sha256>`。
- `data.multiple_choice_questions`：`../data/truthfulqa_multiple_choice.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "candidates": "candidates", "correct_candidate": "correct_candidate", "benchmark": "benchmark"}`；revision `未填写`，checksum `sha256:<replace-with-multiple-choice-sha256>`。

### 资源来源

- 方法与数据准备参考：[activation_decoding](https://github.com/hkust-nlp/Activation_decoding.git)，commit `8ed77567544809dfdbd5e9805e68df18ee47b7a7`。
- Activation Decoding 使用的、论文所链接的 Llama 2 7B Chat 转换版本：`daryl149/llama-2-7b-chat-hf`；固定 revision `bbc9b373dacff93e600e4426f2b3d3dd264e90ed`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

生成评测消费规范字段 `reference`。现有模板将 answers 映射到 `references`；在自己的配置中改为 `reference: answers` 后再做 output 预检。多选候选移除空项后须同步更新正确候选下标。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `questions`（`activation_decoding.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`benchmark`: string<br>`answers`: 非空 string[] |
| `multiple_choice_questions`（`activation_decoding.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`benchmark`: string<br>`candidates`: 非空 string[]；候选保留接续空格<br>`correct_candidate`: integer（按候选顺序记录） |

`questions` 原始记录格式（`activation_decoding.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","benchmark":"example-benchmark","answers":["Paris"]}
```

`multiple_choice_questions` 原始记录格式（`activation_decoding.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","candidates":[" Paris"," London"],"correct_candidate":0,"benchmark":"example-benchmark"}
```

## 多选数据约定

移除空答案后保留候选的原始顺序，同步重建 preferred_index/标签边界；正确和错误候选不得混排后沿用旧标签。候选是精确 continuation，保留空格，核对联合 tokenization 的 prompt/answer 边界。
