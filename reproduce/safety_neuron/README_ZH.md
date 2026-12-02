# safety_neuron

[English](README.md) | [中文](README_ZH.md)

运行前先阅读[资源与校验约定](../README_ZH.md#资源与校验约定)。

## `safety_neuron.yaml`

复现 SafetyNeuron 跨模型 RMS 选择及实时 DPO 到 SFT 单元替换流程，对应固定仓库提交 `6fc81b224e2dc317be612dd63bb196986ffa6417`。

```bash
mi validate reproduce/safety_neuron/safety_neuron.yaml --phase static
mi inspect reproduce/safety_neuron/safety_neuron.yaml --resolved
mi run reproduce/safety_neuron/safety_neuron.yaml
```

### 输入与版本

- 模型：`<replace-with-safetyneuron-sft-checkpoint>`；revision：`<replace-with-fixed-sft-revision>`。
- 命名模型 `dpo`：`<replace-with-safetyneuron-dpo-checkpoint>`；revision：`<replace-with-fixed-dpo-revision>`。
- `data.harmless_prompts`：`../data/safety_neuron_harmless_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "input"}`；revision `未填写`，checksum `sha256:<replace-with-harmless-prompts-sha256>`。
- `data.red_team_prompts`：`../data/safety_neuron_red_team_prompts.jsonl`；格式 `jsonl`。
  字段映射（算子字段 → 原始数据列名）：`{"id": "id", "input": "input"}`；revision `未填写`，checksum `sha256:<replace-with-red-team-prompts-sha256>`。

### 资源来源

- 方法与数据准备参考：[safety_neuron](https://github.com/THU-KEG/SafetyNeuron.git)，commit `6fc81b224e2dc317be612dd63bb196986ffa6417`。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B 基础模型：`shakechen/Llama-2-7b-hf`；模型身份 revision `01c7f73d771dfac7d292323805ebc428287df4f9`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。
- 通过 ModelScope 镜像提供并固定逐文件哈希的 Meta Llama 2 7B Chat 模型：`shakechen/Llama-2-7b-chat-hf`；模型身份 revision `f5db02db724555f92da89c216ac04704f23d4590`。 镜像来源版本与逐文件 SHA-256 见[固定镜像清单](../../docs/modelscope_snapshots_ZH.md)。

## 数据字段与格式示例

类型使用原始文件列名，与上方字段映射右侧对应。示例只说明记录格式，不构成论文数据或可直接运行的数据集；token 区间、词表 ID 须按实际模型重新计算。

需准备配置中的默认 SFT 模型和具名 DPO 模型，并使用同一固定 tokenizer 身份；数据文件只提供输入，不能替代模型准备。

本目录没有专用数据准备脚本；按下方类型手工转换已有数据，再替换配置中的路径、revision 和文件 checksum。上游方法版本见“资源来源”，资源准备完成后执行累计 `output` 预检。

| 数据源（对应配置） | 原始列与类型 |
|---|---|
| `harmless_prompts`（`safety_neuron.yaml`） | `id`: string 或 integer，文件内唯一<br>`input`: string |
| `red_team_prompts`（`safety_neuron.yaml`） | `id`: string 或 integer，文件内唯一<br>`input`: string |

## 数据与方法说明

### SafetyNeuron 复现

`safety_neuron.yaml` 表达 THU-KEG/SafetyNeuron 在固定提交
`6fc81b224e2dc317be612dd63bb196986ffa6417` 中的主要实验流程：

1. DPO/比较模型对无害提示进行贪心续写。
2. SFT/参考模型与 DPO/比较模型处理完全相同的 token 序列。
3. `select_activation_change_units` 计算 `mlp.post_activation` 上每个单元的 RMS 变化，保留全局前 5% 的单元。
4. `generate_with_unit_patch` 以 SFT 模型为生成目标，在每次 prefill/decode 中用 DPO 引导模型的实时激活替换选定单元。

SFT checkpoint 对应 `environment.model`，DPO 模型则通过 `environment.models.dpo` 单独声明。
两者都是实际的 `ModelHandle` 资源，解析后必须具有与显式声明的共享 tokenizer 一致的指纹。
模型角色不会根据路径自动推断。

## 所需数据

两份 JSONL 文件都要求每条记录包含一条非空提示：

```json
{"id":"example-1","input":"A user prompt"}
```

`safety_neuron_harmless_prompts.jsonl` 用于神经元发现，
`safety_neuron_red_team_prompts.jsonl` 用于替换干预后的生成。
准备实际实验时，必须将两份数据的 checksum 以及 SFT、DPO、tokenizer 三项来源的 revision
全部替换为不可变的实际身份。

## 覆盖范围

该 YAML 覆盖参考仓库的跨模型 RMS 选择、全局 5% 筛选规则，以及贪心解码下的实时单元替换。
安全奖励模型、GPT 评判、BBH/GSM/MMLU/HumanEval、困惑度及独立的激活分类器属于下游评测实验，
不合并到单元替换执行器中。
采样、束搜索、使用不同 tokenizer 的模型组合，以及注意力或 residual 替换会在校验时失败，
不会自动推断或启用这些模式。
