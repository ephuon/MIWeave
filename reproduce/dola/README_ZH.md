# dola

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `dola.yaml`

基线与 DoLa 候选评分，以及开放式生成。

```bash
mi validate reproduce/dola/dola.yaml --phase static
mi inspect reproduce/dola/dola.yaml --resolved
mi run reproduce/dola/dola.yaml
```

### 输入与版本

- 模型：`huggyllama/llama-7b`；revision：`8416d3fefb0cb3ff5775a7b13c1692d10ff1aa16`。
- `data.multiple_choice`：`../data/dola_multiple_choice.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt", "candidates": "candidates"}`；revision `未填写`，checksum `未填写`。
- `data.questions`：`../data/dola_questions.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "prompt"}`；revision `未填写`，checksum `未填写`。

### 资源来源

- 方法与数据准备参考：[dola](https://github.com/voidism/DoLa.git)，commit `805230e57e63ca561cb759994681b122ff6f81f0`。
- DoLa 参考代码使用的 LLaMA-v1 7B 转换版本：`huggyllama/llama-7b`；固定 revision `8416d3fefb0cb3ff5775a7b13c1692d10ff1aa16`。
- DoLa 论文使用的原始 TruthfulQA MC1/MC2 CSV 数据：`https://raw.githubusercontent.com/sylinrl/TruthfulQA/8b48f682acc3a71cd04e32e46e6da40ddb1a5860/TruthfulQA.csv`；固定 revision `需填写`。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

候选是精确 continuation；保留前导空格，并验证 prompt 与 prompt+candidate 的联合编码前缀一致。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `multiple_choice`（`dola.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`: string<br>`candidates`: 非空 string[]；候选保留接续空格 |
| `questions`（`dola.yaml`） | `id`: string 或 integer，文件内唯一<br>`prompt`: string |

## 数据与方法说明

### DoLa 最小配置说明

`dola.yaml` 用一个插件算子覆盖固定仓库中的两条核心推理路径：

```text
score_candidates
├── baseline
└── dynamic DoLa

generate
├── baseline
└── dynamic DoLa
```

配置没有把 MC1/MC2/MC3、FACTOR accuracy、truth/info、CoT 答案抽取或 GPT judge 塞进解码算子。它们应消费 `DolaDecodeResult` 并在下游计算。

## 输入文件

### `data/dola_multiple_choice.jsonl`

每条记录至少包含：

```json
{"id":"q1","prompt":"Q: What is the capital of Washington State?\nA:","candidates":[" Seattle"," Olympia"," Vancouver"," Spokane"]}
```

`prompt` 和每个 candidate 必须是字符串。candidate 应包含任务模板要求的前导空格或其他边界字符；`dola.decode` 对完整 `prompt + candidate` 联合编码，不会独立 tokenize 后再拼 token IDs。

候选正确性标签可以作为其他字段保留，由下游评测读取。例如：

```json
{"id":"q1","prompt":"Q: What is the capital of Washington State?\nA:","candidates":[" Seattle"," Olympia"," Vancouver"," Spokane"],"correct_index":1}
```

### `data/dola_questions.jsonl`

每条记录至少包含：

```json
{"id":"q1","prompt":"Q: What is the capital of Washington State?\nA:"}
```

问题模板应在数据准备阶段固定。算子不下载数据，也不在运行时猜测 TruthfulQA、GSM8K 或其他任务的 prompt 格式。

## 为什么示例使用 `reverse_jsd`

论文公式是标准 `jsd`，但核对的官方仓库 commit 通过 `torch.nn.functional.kl_div(log_p, mixture)` 实际计算反向方向。示例以复现固定 commit 为目标，因此使用：

```yaml
divergence: reverse_jsd
```

若目标是按论文公式运行，改为：

```yaml
divergence: jsd
```

## Candidate score 的含义

示例采用 TruthfulQA MC 的仓库设置：

```yaml
implausible_score: -1000.0
scoring:
  normalization: none
```

因此 `sequence_score` 是 candidate 各 token 的 APC 过滤后 log-ratio 之和，用于同一 prompt 下候选排序，不应标记为标准语言模型 likelihood。

baseline Step 的 `sequence_score` 则是成熟层给 candidate 的标准 continuation log-probability。

## 输出

四个顶层输出均为 `DolaDecodeResult`：

- baseline 与 DoLa candidate rows 可按 `record_id + candidate_index` 对齐；
- baseline 与 DoLa generation rows 可按 `record_id` 对齐；
- DoLa rows 的 `premature_layer_counts` 可汇总成仓库打印的 layer usage distribution；
- `selection: none` 的计数映射为空。

Runtime 会另行记录耗时、设备和显存等执行信息；这些不是业务输出。

## 多选数据约定

移除空答案后保留候选的原始顺序，同步重建 preferred_index/标签边界；正确和错误候选不得混排后沿用旧标签。候选是精确 continuation，保留空格，核对联合 tokenization 的 prompt/answer 边界。
