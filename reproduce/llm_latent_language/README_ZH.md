# llm_latent_language

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `llm_latent_language.yaml`

复现逐层词表投影实验，对应固定仓库提交 `d0e4f292f204d69bf9bc51cbe35e73e4f66e896f`。

```bash
mi validate reproduce/llm_latent_language/llm_latent_language.yaml --phase static
mi inspect reproduce/llm_latent_language/llm_latent_language.yaml --resolved
mi run reproduce/llm_latent_language/llm_latent_language.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.translation_and_cloze`：`../data/llm_latent_language_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "task": "task", "language": "language", "english_token_ids": "english_token_ids", "target_token_ids": "target_token_ids"}`；revision `未填写`，checksum `sha256:<replace-with-prompt-data-sha256>`。

### 资源来源

- 方法与数据准备参考：[llm_latent_language](https://github.com/epfl-dlab/llm-latent-language.git)，commit `d0e4f292f204d69bf9bc51cbe35e73e4f66e896f`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B 基础模型：`shakechen/Llama-2-7b-hf`；模型身份 revision `01c7f73d771dfac7d292323805ebc428287df4f9`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

候选 ID 由同一固定 tokenizer 产生，分别对应英语和目标语言，不要把字符串答案直接填入 token ID 数组。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `translation_and_cloze`（`llm_latent_language.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`task`、`language`: string<br>`english_token_ids`、`target_token_ids`: 非空非负 integer[]，使用运行模型的词表 |

`translation_and_cloze` 原始记录格式（`llm_latent_language.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in","task":"example-task","language":"en","english_token_ids":[1],"target_token_ids":[2]}
```
