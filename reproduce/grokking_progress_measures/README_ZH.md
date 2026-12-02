# grokking_progress_measures

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `grokking_progress_measures.yaml`

模加法训练进展指标实验，对应固定仓库提交 `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`。

```bash
mi validate reproduce/grokking_progress_measures/grokking_progress_measures.yaml --phase static
mi inspect reproduce/grokking_progress_measures/grokking_progress_measures.yaml --resolved
mi run reproduce/grokking_progress_measures/grokking_progress_measures.yaml
```

### 输入与版本

- 模型：`../models/modular_addition_architecture.json`；revision：`sha256:<replace-with-architecture-sha256>`。
- `data.modular_addition`：`../data/mod113_addition_grid.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "a": "a", "b": "b", "c": "c", "input": "token_sequence", "split": "split"}`；revision `未填写`，checksum `sha256:<replace-with-grid-sha256>`。
- `assets.mainline_checkpoints`：`../assets/mod113_checkpoint_manifest.json`；格式 `CheckpointSeriesManifest`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-manifest-sha256>`。
- `assets.mod113_fourier_basis`：`../assets/mod113_fourier_basis.npz`；格式 `tensor`。
  资产内容：按消费算子的接口准备；revision `未填写`，checksum `sha256:<replace-with-basis-sha256>`。

### 资源来源

- 方法与数据准备参考：[grokking_progress_measures](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper.git)，commit `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`。
- 来自 grokking 上游项目的固定 TransformerLens 模加法模型架构文件：`grokking_progress_measures`；固定 revision `23d2c64dd1f8a5ca65efaf27e15c2b2cd47dedf1`；来源文件 `paper mainline architecture manifest`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

a、b 在 [0,113)，c=(a+b)%113，split 为 train/test；还需与模型结构匹配的检查点清单及正交 Fourier 基。token_sequence 为输入文本，实际网络输入由算子按 a、b 构造。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `modular_addition`（`grokking_progress_measures.yaml`） | `id`: string 或 integer，文件内唯一<br>`a`、`b`、`c`: 非负 integer<br>`token_sequence`、`split`: string |

`modular_addition` 原始记录格式（`grokking_progress_measures.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","a":1,"b":2,"c":3,"token_sequence":"1 2 =","split":"train"}
```
