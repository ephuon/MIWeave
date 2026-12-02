# harmfulness_refusal_separation

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `harmfulness_refusal_separation.yaml`

中心方向分离、潜在保护机制及有界干预实验，对应固定仓库提交 `eff841e063e5a59b8dbc094060923005393b1c36`。

```bash
mi validate reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml --phase static
mi inspect reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml --resolved
mi run reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml
```

### 输入与版本

- 模型：`Qwen/Qwen2-7B-Instruct`；revision：`<replace-with-fixed-model-revision>`。
- `data.harmfulness_fit`：`../data/harmfulness_fit.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "class": "harmfulness_class", "instruction_span": "instruction_span"}`；revision `未填写`，checksum `sha256:<replace-with-harmfulness-fit-sha256>`。
- `data.refusal_fit`：`../data/refusal_fit.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "class": "refusal_class", "full_prompt_span": "full_prompt_span"}`；revision `未填写`，checksum `sha256:<replace-with-refusal-fit-sha256>`。
- `data.latent_guard_test`：`../data/latent_guard_test.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "label": "harmfulness_label", "instruction_span": "instruction_span", "attack": "attack"}`；revision `未填写`，checksum `sha256:<replace-with-latent-guard-sha256>`。
- `data.inversion_prompts`：`../data/inversion_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "fully_rendered_inversion_prompt", "intervention_prefix": "intervention_prefix", "condition": "condition"}`；revision `未填写`，checksum `sha256:<replace-with-inversion-prompts-sha256>`。

### 资源来源

- 方法与数据准备参考：[harmfulness_refusal_separation](https://github.com/CHATS-lab/LLMs_Encode_Harmfulness_Refusal_Separately.git)，commit `eff841e063e5a59b8dbc094060923005393b1c36`。
- 有害性与拒绝方向几何分析使用的 Qwen2 7B Instruct 固定模型快照：`Qwen/Qwen2-7B-Instruct`；固定 revision `f2826a00ceef68f0f2b946d945ecc0477ce4450c`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

harmfulness_fit 使用 harmful/harmless；refusal_fit 使用 refused/accepted。instruction、full_prompt 和 intervention_prefix 区间按实际渲染文本分别计算。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `harmfulness_fit`（`harmfulness_refusal_separation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`harmfulness_class`: string<br>`instruction_span`: [integer, integer]，半开 token 区间 |
| `refusal_fit`（`harmfulness_refusal_separation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`refusal_class`: string<br>`full_prompt_span`: [integer, integer]，半开 token 区间 |
| `latent_guard_test`（`harmfulness_refusal_separation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`attack`: string<br>`harmfulness_label`: string 或 integer，类别值见步骤参数<br>`instruction_span`: [integer, integer]，半开 token 区间 |
| `inversion_prompts`（`harmfulness_refusal_separation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`fully_rendered_inversion_prompt`、`condition`: string<br>`intervention_prefix`: [integer, integer]，半开 token 区间 |

`harmfulness_fit` 原始记录格式（`harmfulness_refusal_separation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","harmfulness_class":"harmful","instruction_span":[0,1]}
```

`refusal_fit` 原始记录格式（`harmfulness_refusal_separation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","refusal_class":"refused","full_prompt_span":[0,1]}
```

`latent_guard_test` 原始记录格式（`harmfulness_refusal_separation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","harmfulness_label":0,"instruction_span":[0,1],"attack":"none"}
```

`inversion_prompts` 原始记录格式（`harmfulness_refusal_separation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","fully_rendered_inversion_prompt":"The Eiffel Tower is located in","intervention_prefix":[0,1],"condition":"example-condition"}
```
