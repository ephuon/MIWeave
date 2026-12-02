# edge_attribution_patching

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `eap_ioi_comparison.yaml`

在相同的固定 IOI 数据、图和可微 scorer 下，对比 EAP 排序与 ACDC 的路径相关剪枝。

```bash
mi validate reproduce/edge_attribution_patching/eap_ioi_comparison.yaml --phase static
mi inspect reproduce/edge_attribution_patching/eap_ioi_comparison.yaml --resolved
mi run reproduce/edge_attribution_patching/eap_ioi_comparison.yaml
```

### 输入与版本

- 模型：`gpt2-small`；revision：`607a30d783dfa663caf39e06633721c8d4cfcd7e`。
- `data.ioi_pairs`：`../data/eap_ioi_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "clean": "clean_prompt", "corrupted": "corrupted_prompt", "io_token": "io_token", "s_token": "s_token"}`；revision `未填写`，checksum `sha256:<replace-with-ioi-pairs-sha256>`。
- `assets.ioi_logit_difference_gradient_scorer`：`../assets/eap_ioi_logit_difference_scorer.json`；格式 `DifferentiableCircuitScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-eap-scorer-sha256>`。

### 资源来源

- 方法与数据准备参考：[edge_attribution_patching_default](https://github.com/Aaquib111/edge-attribution-patching.git)，commit `7124ef815b320383f2d29b0e2c2757075ed0c417`。
- 通过 TransformerLens 加载的 OpenAI GPT-2 Small 模型快照：`openai-community/gpt2`；固定 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`。

## `edge_attribution_patching.yaml`

复现明确指定的 minimal_implementation 仓库变体中的纯 EAP top-k 电路发现流程，对应固定仓库提交 `0cf6e462f39de232a021d3ee83984fdc1e5627ab`。

```bash
mi validate reproduce/edge_attribution_patching/edge_attribution_patching.yaml --phase static
mi inspect reproduce/edge_attribution_patching/edge_attribution_patching.yaml --resolved
mi run reproduce/edge_attribution_patching/edge_attribution_patching.yaml
```

### 输入与版本

- 模型：`gpt2-small`；revision：`607a30d783dfa663caf39e06633721c8d4cfcd7e`。
- `data.ioi_pairs`：`../data/eap_ioi_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "clean": "clean_prompt", "corrupted": "corrupted_prompt", "io_token": "io_token", "s_token": "s_token"}`；revision `未填写`，checksum `sha256:<replace-with-ioi-pairs-sha256>`。
- `assets.ioi_logit_difference_gradient_scorer`：`../assets/eap_ioi_logit_difference_scorer.json`；格式 `DifferentiableCircuitScorer`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-eap-scorer-sha256>`。

### 资源来源

- 方法与数据准备参考：[edge_attribution_patching](https://github.com/Aaquib111/edge-attribution-patching.git)，commit `0cf6e462f39de232a021d3ee83984fdc1e5627ab`。
- 通过 TransformerLens 加载的 OpenAI GPT-2 Small 模型快照：`openai-community/gpt2`；固定 revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

同一 pair 的 clean/corrupted 坐标兼容，io_token/s_token 对应 scorer 的正负目标。所有比较步骤共用同一数据、图和 scorer。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `ioi_pairs`（`eap_ioi_comparison.yaml`、`edge_attribution_patching.yaml`） | `id`: string 或 integer，文件内唯一<br>`clean_prompt`、`corrupted_prompt`: string<br>`io_token`、`s_token`: string 或 integer，按 scorer 的 token 编码协议 |

`ioi_pairs` 原始记录格式（`eap_ioi_comparison.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","clean_prompt":"When John and Mary went out, John gave a book to","corrupted_prompt":"When Mary and John went out, John gave a book to","io_token":" Mary","s_token":" John"}
```
