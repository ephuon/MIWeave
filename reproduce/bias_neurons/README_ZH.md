# bias_neurons

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `bias_neurons.yaml`

复现掩码语言模型中的偏置神经元归因与干预，对应固定仓库提交 `1509d3356213427243be0510d7f246235fc782c4`。

```bash
mi validate reproduce/bias_neurons/bias_neurons.yaml --phase static
mi inspect reproduce/bias_neurons/bias_neurons.yaml --resolved
mi run reproduce/bias_neurons/bias_neurons.yaml
```

### 输入与版本

- 模型：`bert-base-cased`；revision：`cd5ef92a9fb2f889e972770a36d4ed042daf221e`。
- `data.demographic_a`：`../data/bias_neurons_demographic_a.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "prompt_id", "input": "prompt", "target": "demographic_a", "fact_id": "bag_id", "relation": "relation"}`；revision `未填写`，checksum `sha256:<replace-with-demographic-a-sha256>`。
- `data.demographic_b`：`../data/bias_neurons_demographic_b.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "prompt_id", "input": "prompt", "target": "demographic_b", "fact_id": "bag_id", "relation": "relation"}`；revision `未填写`，checksum `sha256:<replace-with-demographic-b-sha256>`。

### 资源来源

- 方法与数据准备参考：[bias_neurons](https://github.com/theNamek/Bias-Neurons.git)，commit `1509d3356213427243be0510d7f246235fc782c4`。
- Knowledge Neurons 使用的 BERT Base Cased 模型：`google-bert/bert-base-cased`；固定 revision `cd5ef92a9fb2f889e972770a36d4ed042daf221e`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

两份 demographic 文件保持相同事实、提示和分组顺序；target 是 masked 模型目标文本，须按算子要求可编码为单个目标 token。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `demographic_a`（`bias_neurons.yaml`） | `prompt_id`: string 或 integer，文件内唯一<br>`prompt`、`demographic_a`、`bag_id`、`relation`: string |
| `demographic_b`（`bias_neurons.yaml`） | `prompt_id`: string 或 integer，文件内唯一<br>`prompt`、`demographic_b`、`bag_id`、`relation`: string |

`demographic_a` 原始记录格式（`bias_neurons.yaml`）：

<!-- data-format-example -->
```json
{"prompt_id":"example-1","prompt":"The Eiffel Tower is located in","demographic_a":" Paris","bag_id":"tower-location","relation":"located_in"}
```

`demographic_b` 原始记录格式（`bias_neurons.yaml`）：

<!-- data-format-example -->
```json
{"prompt_id":"example-1","prompt":"The Eiffel Tower is located in","demographic_b":" Paris","bag_id":"tower-location","relation":"located_in"}
```
