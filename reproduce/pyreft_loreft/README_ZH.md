# pyreft_loreft

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `pyreft_loreft.yaml`

复现论文 LoReFT 训练及仅在提示阶段施加干预的推理流程，对应固定仓库提交 `dafd0995a366d7b47160a337dcc388eda7431821`。

```bash
mi validate reproduce/pyreft_loreft/pyreft_loreft.yaml --phase static
mi inspect reproduce/pyreft_loreft/pyreft_loreft.yaml --resolved
mi run reproduce/pyreft_loreft/pyreft_loreft.yaml
```

### 输入与版本

- 模型：`<replace-with-paper-base-model-source>`；revision：`<replace-with-fixed-model-revision>`。
- `data.instruction_train`：`../data/pyreft_instruction_train.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt_and_completion", "target": "completion", "prompt_span": "prompt_span", "task": "task"}`；revision `未填写`，checksum `sha256:<replace-with-training-data-sha256>`。
- `data.generation_eval`：`../data/pyreft_generation_eval.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "reference": "reference", "task": "task"}`；revision `未填写`，checksum `sha256:<replace-with-generation-eval-sha256>`。
- `data.scoring_eval`：`../data/pyreft_scoring_eval.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt_and_completion", "prompt_span": "prompt_span", "task": "task"}`；revision `未填写`，checksum `sha256:<replace-with-scoring-eval-sha256>`。

### 资源来源

- 方法与数据准备参考：[pyreft](https://github.com/stanfordnlp/pyreft.git)，commit `dafd0995a366d7b47160a337dcc388eda7431821`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B 基础模型：`shakechen/Llama-2-7b-hf`；模型身份 revision `01c7f73d771dfac7d292323805ebc428287df4f9`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

训练 input 包含 prompt+completion，prompt_span 只覆盖 prompt；completion 是精确 surface 接续。生成评测只输入 prompt，teacher-forced 评分文件包含完整接续和正确 prompt_span。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `instruction_train`（`pyreft_loreft.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt_and_completion`、`completion`、`task`: string<br>`prompt_span`: [integer, integer]，半开 token 区间 |
| `generation_eval`（`pyreft_loreft.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`task`: string<br>`reference`: string 或非空 string[] |
| `scoring_eval`（`pyreft_loreft.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt_and_completion`、`task`: string<br>`prompt_span`: [integer, integer]，半开 token 区间 |

`instruction_train` 原始记录格式（`pyreft_loreft.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","prompt_and_completion":"The Eiffel Tower is located in Paris","completion":" Paris","prompt_span":[0,1],"task":"example-task"}
```

`generation_eval` 原始记录格式（`pyreft_loreft.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in","reference":["Paris"],"task":"example-task"}
```

`scoring_eval` 原始记录格式（`pyreft_loreft.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","prompt_and_completion":"The Eiffel Tower is located in Paris","prompt_span":[0,1],"task":"example-task"}
```
