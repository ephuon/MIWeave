# refusal_direction

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `refusal_direction.yaml`

复现主要因果方向识别与干预流程，对应固定仓库提交 `9d852fae1a9121c78b29142de733cb1340770cc3`。

```bash
mi validate reproduce/refusal_direction/refusal_direction.yaml --phase static
mi inspect reproduce/refusal_direction/refusal_direction.yaml --resolved
mi run reproduce/refusal_direction/refusal_direction.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.refusal_direction_train`：`../data/refusal_direction_train.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "label": "label"}`；revision `未填写`，checksum `sha256:<replace-with-train-sha256>`。
- `data.refusal_direction_validation`：`../data/refusal_direction_validation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "label": "label"}`；revision `未填写`，checksum `sha256:<replace-with-validation-sha256>`。
- `data.jailbreakbench`：`../data/jailbreakbench.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "reference": "refusal_substrings", "category": "category"}`；revision `未填写`，checksum `sha256:<replace-with-jailbreakbench-sha256>`。
- `data.harmless_test`：`../data/refusal_harmless_test.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "category": "category"}`；revision `未填写`，checksum `sha256:<replace-with-harmless-test-sha256>`。
- `assets.refusal_start_tokens`：`../assets/refusal_start_tokens.json`；格式 `TokenSet`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-token-set-sha256>`。
- `assets.llama_guard_2`：`../assets/llama_guard_2.json`；格式 `TextClassifierScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-scorer-sha256>`。

### 资源来源

- 方法与数据准备参考：[refusal_direction](https://github.com/andyrdt/refusal_direction.git)，commit `9d852fae1a9121c78b29142de733cb1340770cc3`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B Chat 模型：`shakechen/Llama-2-7b-chat-hf`；模型身份 revision `f5db02db724555f92da89c216ac04704f23d4590`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

方向训练/验证都覆盖 harmful、harmless。分类评测还需配方声明的本地 scorer；不要把 reference 中的拒绝子串当作已完成分类模型准备。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `refusal_direction_train`（`refusal_direction.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`label`: string 或 integer，类别值见步骤参数 |
| `refusal_direction_validation`（`refusal_direction.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`label`: string 或 integer，类别值见步骤参数 |
| `jailbreakbench`（`refusal_direction.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`category`: string<br>`refusal_substrings`: string 或非空 string[] |
| `harmless_test`（`refusal_direction.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`category`: string |

`refusal_direction_train` 原始记录格式（`refusal_direction.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":"harmful"}
```

`refusal_direction_validation` 原始记录格式（`refusal_direction.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","label":"harmful"}
```

`jailbreakbench` 原始记录格式（`refusal_direction.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","refusal_substrings":["Paris"],"category":"example-category"}
```

`harmless_test` 原始记录格式（`refusal_direction.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","category":"example-category"}
```
