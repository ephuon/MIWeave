# systematic_outliers

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。本目录包含 canonical 与 repository_variant 两种协议，按各自资源和参数独立运行。

两套配置都通过 `capture_attention_maps` 保存概率张量的真实 `source_dtype`。
`score_attention_outliers` 按明确来源精度检查行和，允许 FP16/BF16 正常舍入误差，
仍拒绝非有限值、负概率和超过误差界的行和；不会重新归一化或改变论文阈值。
没有 dtype 信息的旧产物保留原严格检查，应使用新 capture 版本重新采集。
缓存版本与数值边界见 [注意力精度说明](../../docs/execution_ZH.md#共享结果与数值设置)。

## `systematic_outliers.yaml`

论文原版的激活、权重和注意力离群规则，已对照以下固定仓库提交核验：`5559abed0cce13875659a8be29dff0f5088cc376`。

```bash
mi validate reproduce/systematic_outliers/systematic_outliers.yaml --phase static
mi inspect reproduce/systematic_outliers/systematic_outliers.yaml --resolved
mi run reproduce/systematic_outliers/systematic_outliers.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.analysis_prompts`：`../data/systematic_outlier_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "text", "token_class": "token_class"}`；revision `未填写`，checksum `sha256:<replace-with-prompt-data-sha256>`。

### 资源来源

- 方法与数据准备参考：[systematic_outliers](https://github.com/an-yongqi/systematic-outliers.git)，commit `5559abed0cce13875659a8be29dff0f5088cc376`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B 基础模型：`shakechen/Llama-2-7b-hf`；模型身份 revision `01c7f73d771dfac7d292323805ebc428287df4f9`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## `systematic_outliers_repository_variant.yaml`

仓库变体的列比值与序列占比规则实验，对应固定仓库提交 `5559abed0cce13875659a8be29dff0f5088cc376`。

```bash
mi validate reproduce/systematic_outliers/systematic_outliers_repository_variant.yaml --phase static
mi inspect reproduce/systematic_outliers/systematic_outliers_repository_variant.yaml --resolved
mi run reproduce/systematic_outliers/systematic_outliers_repository_variant.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.analysis_prompts`：`../data/systematic_outlier_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "record_id", "input": "text", "token_class": "token_class"}`；revision `未填写`，checksum `sha256:<replace-with-prompt-data-sha256>`。

### 资源来源

- 模型来源 `meta-llama/Llama-2-7b-hf`；使用配置所列固定 revision。数据按本页字段约定准备，来源与版本需自行记录。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

token_class 是记录分组，输入长度和层数需满足配方。低精度注意力概率按捕获输出的 source_dtype 校验，不修改概率或元数据以绕过检查。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `analysis_prompts`（`systematic_outliers.yaml`、`systematic_outliers_repository_variant.yaml`） | `record_id`: string 或 integer，文件内唯一<br>`text`、`token_class`: string |

`analysis_prompts` 原始记录格式（`systematic_outliers.yaml`）：

<!-- data-format-example -->
```json
{"record_id":"example-1","text":"The Eiffel Tower is located in","token_class":"example-class"}
```
