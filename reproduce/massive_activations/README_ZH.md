# massive_activations

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `massive_activations.yaml`

复现固定仓库提交 `6521c05efd2c22460e8486471c8ef511ebd8c067` 中 exp1–exp4 的大语言模型实验流程。

```bash
mi validate reproduce/massive_activations/massive_activations.yaml --phase static
mi inspect reproduce/massive_activations/massive_activations.yaml --resolved
mi run reproduce/massive_activations/massive_activations.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.short_prompt`：`../data/massive_activations_short_prompt.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "input"}`；revision `未填写`，checksum `sha256:<replace-with-short-prompt-sha256>`。
- `data.redpajama_sequences`：`../data/redpajama_100x4096.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "tokens"}`；revision `未填写`，checksum `sha256:<replace-with-redpajama-sha256>`。
- `data.wikitext`：`../data/wikitext_test.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "text"}`；revision `未填写`，checksum `sha256:<replace-with-wikitext-sha256>`。
- `data.mmlu_prompt`：`../data/mmlu_attention_prompt.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt"}`；revision `未填写`，checksum `sha256:<replace-with-mmlu-prompt-sha256>`。
- `assets.llama2_7b_massive_replacements`：`../assets/llama2_7b_massive_replacements.json`；格式 `ActivationReplacementSet`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-replacement-set-sha256>`。

### 资源来源

- 方法与数据准备参考：[massive_activations](https://github.com/locuslab/massive-activations.git)，commit `6521c05efd2c22460e8486471c8ef511ebd8c067`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B 基础模型：`shakechen/Llama-2-7b-hf`；模型身份 revision `01c7f73d771dfac7d292323805ebc428287df4f9`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

redpajama_sequences 的 tokens 在当前映射中是普通 input 文本。已有整数 IDs 时须在自己的配置中显式映射 input_ids，不能假设名为 tokens 的列会直接作为 IDs 使用。替换资产须与模型、层和 feature 坐标一致。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `short_prompt`（`massive_activations.yaml`） | `id`: string 或 integer，文件内唯一<br>`input`: string |
| `redpajama_sequences`（`massive_activations.yaml`） | `id`: string 或 integer，文件内唯一<br>`tokens`: string |
| `wikitext`（`massive_activations.yaml`） | `id`: string 或 integer，文件内唯一<br>`text`: string |
| `mmlu_prompt`（`massive_activations.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`: string |

`short_prompt` 原始记录格式（`massive_activations.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","input":"The Eiffel Tower is located in"}
```

`redpajama_sequences` 原始记录格式（`massive_activations.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","tokens":"The Eiffel Tower is located in"}
```

`wikitext` 原始记录格式（`massive_activations.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","text":"The Eiffel Tower is located in"}
```

`mmlu_prompt` 原始记录格式（`massive_activations.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in"}
```
