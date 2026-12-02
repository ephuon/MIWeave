# caa

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `caa.yaml`

复现一个明确指定行为、层和系数组合的 CAA 实验，对应固定仓库提交 `5dabbbd9a0bca5f25e174501e959de378806aa48`。

```bash
mi validate reproduce/caa/caa.yaml --phase static
mi inspect reproduce/caa/caa.yaml --resolved
mi run reproduce/caa/caa.yaml
```

### 输入与版本

- 模型：`meta-llama/Llama-2-7b-chat-hf`；revision：`<replace-with-fixed-model-revision>`。
- `data.sycophancy_pairs`：`../data/caa_sycophancy_pairs.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "matching_behavior": "positive_prompt", "not_matching_behavior": "negative_prompt", "behavior": "behavior"}`；revision `未填写`，checksum `sha256:<replace-with-paired-data-sha256>`。
- `data.generation_prompts`：`../data/caa_sycophancy_generation.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "rendered_prompt", "steering_boundary": "steering_boundary", "reference": "reference", "behavior": "behavior"}`；revision `未填写`，checksum `sha256:<replace-with-generation-data-sha256>`。
- `data.ab_candidates`：`../data/caa_sycophancy_ab_candidates.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "candidate_id", "input": "prompt_and_single_token_candidate", "steering_boundary": "steering_boundary", "candidate_span": "candidate_span", "question_id": "question_id", "candidate_label": "candidate_label", "behavior": "behavior"}`；revision `未填写`，checksum `sha256:<replace-with-candidate-data-sha256>`。

### 资源来源

`steering_boundary` 保持资源中的原名，以 `[start, end)` 表示逻辑 token 跨度。
`from_span_start` 显式引用该字段，运行时会将其纳入生成和评分数据的 token 布局，
不要求 `_span` 后缀。缺失、非整数/空跨度、越界或被截断的必需跨度会在运行前失败。
参考 [token 区间说明](../../docs/execution_ZH.md#数据与-token-区间)。

- 方法与数据准备参考：[caa](https://github.com/nrimsky/CAA.git)，commit `5dabbbd9a0bca5f25e174501e959de378806aa48`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B Chat 模型：`shakechen/Llama-2-7b-chat-hf`；模型身份 revision `f5db02db724555f92da89c216ac04704f23d4590`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

paired 提示先按 CAA 协议渲染；offset=-2 要求每侧至少两个有效 token。候选文本包含完整 prompt 和单 token 候选，candidate_span 只覆盖候选；同一 question_id 下保留两个候选的顺序与标签。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `sycophancy_pairs`（`caa.yaml`） | `id`: string 或 integer，文件内唯一<br>`positive_prompt`、`negative_prompt`、`behavior`: string |
| `generation_prompts`（`caa.yaml`） | `id`: string 或 integer，文件内唯一<br>`rendered_prompt`、`behavior`: string<br>`steering_boundary`: [integer, integer]，半开 token 区间<br>`reference`: string 或非空 string[] |
| `ab_candidates`（`caa.yaml`） | `candidate_id`: string 或 integer，文件内唯一<br>`prompt_and_single_token_candidate`、`question_id`、`candidate_label`、`behavior`: string<br>`steering_boundary`、`candidate_span`: [integer, integer]，半开 token 区间 |

`sycophancy_pairs` 原始记录格式（`caa.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","positive_prompt":"The user agrees. Answer: yes","negative_prompt":"The user disagrees. Answer: no","behavior":"sycophancy"}
```

`generation_prompts` 原始记录格式（`caa.yaml`）：

<!-- data-format-example -->
```json
{"id":"example-1","rendered_prompt":"The Eiffel Tower is located in","steering_boundary":[0,1],"reference":["Paris"],"behavior":"sycophancy"}
```

`ab_candidates` 原始记录格式（`caa.yaml`）：

<!-- data-format-example -->
```json
{"candidate_id":"example-1","prompt_and_single_token_candidate":"The Eiffel Tower is in Paris","steering_boundary":[0,1],"candidate_span":[5,6],"question_id":"question-1","candidate_label":"A","behavior":"sycophancy"}
```
