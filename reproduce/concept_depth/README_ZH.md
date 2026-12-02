# concept_depth

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。本目录包含 canonical 与 repository_variant 两种协议，按各自资源和参数独立运行。

## `concept_depth.yaml`

复现论文采用 80/20 数据划分的逐层线性探针方法，对应固定仓库提交 `4902d58365f7cdc603cfe71c0b627dfbcd1a1125`。

```bash
mi validate reproduce/concept_depth/concept_depth.yaml --phase static
mi inspect reproduce/concept_depth/concept_depth.yaml --resolved
mi run reproduce/concept_depth/concept_depth.yaml
```

### 输入与版本

- 模型：`google/gemma-2b`；revision：`<replace-with-fixed-model-revision>`。
- `data.concept_examples`：`../data/concept_depth_examples.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "label": "label", "dataset_id": "dataset_id", "noise_variant": "noise_variant"}`；revision `未填写`，checksum `sha256:<replace-with-concept-data-sha256>`。

### 资源来源

- 方法与数据准备参考：[concept_depth](https://github.com/Luckfort/CD.git)，commit `4902d58365f7cdc603cfe71c0b627dfbcd1a1125`。
- Concept Depth 使用的 Google Gemma 2B 固定模型快照：`google/gemma-2b`；固定 revision `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`。

## `concept_depth_repository_variant.yaml`

复现固定仓库中采用 60/40 数据划分的 sklearn L2 逻辑回归逐层探针变体，对应固定仓库提交 `4902d58365f7cdc603cfe71c0b627dfbcd1a1125`。

```bash
mi validate reproduce/concept_depth/concept_depth_repository_variant.yaml --phase static
mi inspect reproduce/concept_depth/concept_depth_repository_variant.yaml --resolved
mi run reproduce/concept_depth/concept_depth_repository_variant.yaml
```

### 输入与版本

- 模型：`google/gemma-2b`；revision：`<replace-with-fixed-model-revision>`。
- `data.concept_examples`：`../data/concept_depth_examples.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "label": "label", "dataset_id": "dataset_id", "noise_variant": "noise_variant", "probe_split": "probe_split"}`；revision `未填写`，checksum `sha256:<replace-with-concept-data-sha256>`。

### 资源来源

- 方法与数据准备参考：[concept_depth](https://github.com/Luckfort/CD.git)，commit `4902d58365f7cdc603cfe71c0b627dfbcd1a1125`。
- Concept Depth 使用的 Google Gemma 2B 固定模型快照：`google/gemma-2b`；固定 revision `9cf48e52b224239de00d483ec8eb84fb8d0f3a3a`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

随机切分每类至少两条记录；repository_variant 还需 probe_split，值为 train/validation/test，并向 train_probe 传入 data。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `concept_examples`（`concept_depth.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`dataset_id`、`noise_variant`: string<br>`label`: string 或 integer，类别值见步骤参数 |
| `concept_examples`（`concept_depth_repository_variant.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`dataset_id`、`noise_variant`、`probe_split`: string<br>`label`: string 或 integer，类别值见步骤参数 |

`concept_examples` 原始记录格式（`concept_depth.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":0,"dataset_id":"example-dataset","noise_variant":"none"}
```

`concept_examples` 原始记录格式（`concept_depth_repository_variant.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":0,"dataset_id":"example-dataset","noise_variant":"none","probe_split":"train"}
```
