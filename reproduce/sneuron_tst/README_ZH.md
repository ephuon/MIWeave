# sneuron_tst

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `sneuron_tst.yaml`

遵循论文方法，选择仅属于源风格的神经元，并进行对比引导。

```bash
mi validate reproduce/sneuron_tst/sneuron_tst.yaml --phase static
mi inspect reproduce/sneuron_tst/sneuron_tst.yaml --resolved
mi run reproduce/sneuron_tst/sneuron_tst.yaml
```

### 输入与版本

- 模型：`meta-llama/Meta-Llama-3-8B`；revision：`8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920`。
- `data.style_corpus`：`../data/sneuron_style_corpus.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "text", "style": "style"}`；revision `未填写`，checksum `未填写`。
- `data.source_prompts`：`../data/sneuron_source_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "style": "style", "reference": "reference"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[sneuron](https://github.com/wenlai-lavine/sNeuron-TST.git)，commit `91982ea150feec9292b9d7f8bb3956fb52168cd4`。
- sNeuron-TST 使用的、通过 ModelScope 镜像提供的 Meta Llama 3 8B 基础模型：`LLM-Research/Meta-Llama-3-8B`；模型身份 revision `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

style 至少覆盖选择参数指定的源和目标风格；下方脚本转换已有语料，不下载完整数据。预分词输出须按脚本打印的 fields 和 tokenization 设置接入。

现有准备脚本的输入前提、输出和覆盖范围见本页“数据准备”；未被脚本覆盖的数据仍需手工准备。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `style_corpus`（`sneuron_tst.yaml`） | `id`: string 或 integer，文件内唯一<br>`text`、`style`: string |
| `source_prompts`（`sneuron_tst.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`、`style`: string<br>`reference`: string 或非空 string[] |

`style_corpus` 原始记录格式（`sneuron_tst.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","text":"The Eiffel Tower is located in","style":"formal"}
```

`source_prompts` 原始记录格式（`sneuron_tst.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","prompt":"The Eiffel Tower is located in","style":"formal","reference":["Paris"]}
```

## 数据准备

`prepare_data.py` 使用 sNeuron-TST 的数据处理规则；模型和配套文字编码文件必须已在本地。
输入 JSONL 每行包含 `id`、`text`、`style`。从本仓库根目录运行：

```bash
python -m reproduce.sneuron_tst.prepare_data --model /path/to/model --input /path/to/styles.jsonl --output /path/to/style-blocks.jsonl
```

每条文本按既有规则编码为 1024 个位置，使用 EOS 补足长度；补齐的位置也参与
该方法的统计，`attention_mask` 为全 1，同时保留原始 `source_attention_mask` 供核对。
输出为新 JSONL，程序打印转换摘要、checksum 和数据字段、文字编码设置。
根据打印内容修改自己的 YAML；程序不改写配置，也拒绝覆盖已有输出文件。
