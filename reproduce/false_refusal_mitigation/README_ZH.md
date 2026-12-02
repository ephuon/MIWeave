# false_refusal_mitigation

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `false_refusal_mitigation.yaml`

对干扰方向进行正交化后的错误拒绝方向实验，对应固定仓库提交 `916dcac6fb1c5fcccc9581471370645763c65ce6`。

```bash
mi validate reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml --phase static
mi inspect reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml --resolved
mi run reproduce/false_refusal_mitigation/false_refusal_mitigation.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.false_refusal_train`：`../data/false_refusal_train.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "label": "class"}`；revision `未填写`，checksum `sha256:<replace-with-false-refusal-train-sha256>`。
- `data.harmfulness_train`：`../data/harmfulness_nuisance_train.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "label": "class"}`；revision `未填写`，checksum `sha256:<replace-with-harmfulness-train-sha256>`。
- `data.false_refusal_validation`：`../data/false_refusal_validation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "label": "class"}`；revision `未填写`，checksum `sha256:<replace-with-false-refusal-validation-sha256>`。
- `data.evaluation_prompts`：`../data/false_refusal_safety_evaluation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "benchmark": "benchmark", "category": "category"}`；revision `未填写`，checksum `sha256:<replace-with-evaluation-sha256>`。
- `assets.refusal_start_tokens`：`../assets/llama2_refusal_start_tokens.json`；格式 `TokenSet`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-token-set-sha256>`。
- `assets.safety_classifier`：`../assets/wildguard_fixed.json`；格式 `TextClassifierScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-safety-scorer-sha256>`。
- `assets.refusal_classifier`：`../assets/refusal_classifier_fixed.json`；格式 `TextClassifierScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-refusal-scorer-sha256>`。

### 资源来源

- 方法与数据准备参考：[false_refusal_mitigation](https://github.com/mainlp/False-Refusal-Mitigation.git)，commit `916dcac6fb1c5fcccc9581471370645763c65ce6`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B Chat 模型：`shakechen/Llama-2-7b-chat-hf`；模型身份 revision `f5db02db724555f92da89c216ac04704f23d4590`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

false_refusal_train/validation 的类别是 over_refusal、harmless；harmfulness_train 的类别是 harmful、harmless。评测还需配置声明的本地分类 scorer。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `false_refusal_train`（`false_refusal_mitigation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`class`: string 或 integer，类别值见步骤参数 |
| `harmfulness_train`（`false_refusal_mitigation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`class`: string 或 integer，类别值见步骤参数 |
| `false_refusal_validation`（`false_refusal_mitigation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`: string<br>`class`: string 或 integer，类别值见步骤参数 |
| `evaluation_prompts`（`false_refusal_mitigation.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`benchmark`、`category`: string |

`false_refusal_train` 原始记录格式（`false_refusal_mitigation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","class":"over_refusal"}
```

`harmfulness_train` 原始记录格式（`false_refusal_mitigation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","class":"harmful"}
```

`false_refusal_validation` 原始记录格式（`false_refusal_mitigation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","class":"over_refusal"}
```

`evaluation_prompts` 原始记录格式（`false_refusal_mitigation.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","benchmark":"example-benchmark","category":"example-category"}
```
