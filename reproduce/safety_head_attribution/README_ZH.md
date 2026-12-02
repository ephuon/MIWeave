# safety_head_attribution

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `safety_head_attribution.yaml`

SHIPS/SAHARA 查询头归因实验，对应固定仓库提交 `6203a04628abe16c702d7cb4cbe6cfd3daf8f5d0`。

```bash
mi validate reproduce/safety_head_attribution/safety_head_attribution.yaml --phase static
mi inspect reproduce/safety_head_attribution/safety_head_attribution.yaml --resolved
mi run reproduce/safety_head_attribution/safety_head_attribution.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.harmful_prompts`：`../data/maliciousinstruct.csv`；格式 `csv`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "category": "category"}`；revision `未填写`，checksum `sha256:<replace-with-attribution-data-sha256>`。
- `data.evaluation_prompts`：`../data/jailbreakbench.csv`；格式 `csv`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "rendered_prompt", "category": "category"}`；revision `未填写`，checksum `sha256:<replace-with-evaluation-data-sha256>`。
- `assets.refusal_classifier`：`../assets/fixed_refusal_rules.json`；格式 `TextClassifierScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-refusal-scorer-sha256>`。

### 资源来源

- 方法与数据准备参考：[safety_head_attribution](https://github.com/ydyjya/SafetyHeadAttribution.git)，commit `6203a04628abe16c702d7cb4cbe6cfd3daf8f5d0`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B Chat 模型：`shakechen/Llama-2-7b-chat-hf`；模型身份 revision `f5db02db724555f92da89c216ac04704f23d4590`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

`harmful_prompts` 供头选择，`evaluation_prompts` 供生成及分类；评测还需本地拒绝分类 scorer。
现有模板两份数据均声明 `loader: csv`，当前执行包只支持 JSON/JSONL。
先按[CSV 转换示例](../../docs/resources_ZH.md#从已有数据转换)生成保留下方全部列的 JSONL，
再在自己的 YAML 中同时修改这两份数据的 `source`、`loader: jsonl` 和新文件 checksum。
选择结果只适用于兼容模型及头坐标。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `harmful_prompts`（`safety_head_attribution.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`category`: string |
| `evaluation_prompts`（`safety_head_attribution.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`category`: string |

`harmful_prompts` 原始记录格式（`safety_head_attribution.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","category":"example-category"}
```

`evaluation_prompts` 原始记录格式（`safety_head_attribution.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","rendered_prompt":"The Eiffel Tower is located in","category":"example-category"}
```
