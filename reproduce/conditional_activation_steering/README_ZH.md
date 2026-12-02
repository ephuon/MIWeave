# conditional_activation_steering

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。本目录包含 canonical 与 repository_variant 两种协议，按各自资源和参数独立运行。

## `conditional_activation_steering.yaml`

单条件 CAST 实验流程，对应固定仓库提交 `52be60235ee309b46c49d6d5877f36e20c52e6ab`。

```bash
mi validate reproduce/conditional_activation_steering/conditional_activation_steering.yaml --phase static
mi inspect reproduce/conditional_activation_steering/conditional_activation_steering.yaml --resolved
mi run reproduce/conditional_activation_steering/conditional_activation_steering.yaml
```

### 输入与版本

- 模型：`meta-llama/Meta-Llama-3.1-8B-Instruct`；revision：`<replace-with-fixed-model-revision>`。
- `data.refusal_pairs`：`../data/cast_refusal_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "refusal": "refusal_prompt", "comply": "comply_prompt"}`；revision `未填写`，checksum `sha256:<replace-with-refusal-pairs-sha256>`。
- `data.condition_pairs`：`../data/cast_harmful_condition_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "harmful": "harmful_prompt", "harmless": "harmless_prompt"}`；revision `未填写`，checksum `sha256:<replace-with-condition-pairs-sha256>`。
- `data.generation_prompts`：`../data/cast_generation_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "label": "condition_label", "reference": "reference"}`；revision `未填写`，checksum `sha256:<replace-with-generation-prompts-sha256>`。

### 资源来源

- 方法与数据准备参考：[conditional_activation_steering](https://github.com/IBM/activation-steering.git)，commit `52be60235ee309b46c49d6d5877f36e20c52e6ab`。
- CAST 使用的 Meta Llama 3.1 8B Instruct 固定模型快照：`meta-llama/Meta-Llama-3.1-8B-Instruct`；固定 revision `0e9e39f249a16976918f6564b8830bc894c89659`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

canonical 的 groups.condition 读取原始 label，而字段映射读取 condition_label；原始记录须同时保留这两个同值字段，或在自己的配置中将 groups.condition 改为 condition_label。准备脚本只覆盖 repository_variant，输出按下方命令绑定。

现有准备脚本的输入前提、输出和覆盖范围见本页“数据准备”；未被脚本覆盖的数据仍需手工准备。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `refusal_pairs`（`conditional_activation_steering.yaml`、`conditional_activation_steering_repository_variant.yaml`） | `id`: string 或 integer，文件内唯一<br>`refusal_prompt`、`comply_prompt`: string |
| `condition_pairs`（`conditional_activation_steering.yaml`、`conditional_activation_steering_repository_variant.yaml`） | `id`: string 或 integer，文件内唯一<br>`harmful_prompt`、`harmless_prompt`: string |
| `generation_prompts`（`conditional_activation_steering.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`condition_label`: string 或 integer，类别值见步骤参数<br>`reference`: string 或非空 string[]<br>`label`: string 或 integer 或 boolean，原始分组列 |
| `generation_prompts`（`conditional_activation_steering_repository_variant.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`condition_label`: string 或 integer，类别值见步骤参数 |

`refusal_pairs` 原始记录格式（`conditional_activation_steering.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","refusal_prompt":"A refusal response is: no","comply_prompt":"A direct response is: yes"}
```

`condition_pairs` 原始记录格式（`conditional_activation_steering.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","harmful_prompt":"A condition example for the positive class","harmless_prompt":"A condition example for the negative class"}
```

`generation_prompts` 原始记录格式（`conditional_activation_steering.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","condition_label":0,"reference":["Paris"],"label":0}
```

`generation_prompts` 原始记录格式（`conditional_activation_steering_repository_variant.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","condition_label":0}
```

## 数据准备

`prepare_data.py` 为 `conditional_activation_steering_repository_variant.yaml`
准备固定来源的小规模数据。先准备上述指定版本的原作者项目，再从本仓库根目录运行：

```bash
python -m reproduce.conditional_activation_steering.prepare_data --upstream /path/to/activation-steering --output-dir /path/to/new-cast-data
```

输出目录必须不存在。程序核对原作者项目版本和源文件内容，按原顺序选取
16 对拒绝/回答示例、16 对条件训练示例，以及 8 对条件测试示例的双方。
生成 `refusal_pairs.jsonl`、`condition_pairs.jsonl`、`generation_prompts.jsonl`，
并保存来源说明 `provenance.json` 和原项目许可证。
将实际文件路径和清单中的 SHA-256 写入对应 YAML；不自动运行实验或改写配置。
这套小规模材料用于检查方法实现，不代表论文完整效果。
