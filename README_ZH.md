# MIWeave

[English](README.md) | [中文](README_ZH.md)

**用 YAML 组合机制可解释性实验。**

选择模型，准备数据，将算子连接成实验步骤。MIWeave 将激活分析、归因、
方向干预、模型编辑、探针、评测、训练与电路发现整合到统一的实验流程中。

[第一个实验](#第一个实验) · [算子目录](docs/operators/README_ZH.md) ·
[实验配方](reproduce/README_ZH.md) · [文档导航](#文档导航)

## 目录

- [项目特色](#项目特色)
- [支持的模型与后端](#支持的模型与后端)
- [支持的方法与实验配方](#支持的方法与实验配方)
- [环境要求](#环境要求)
- [开始使用](#开始使用)
  - [安装](#安装)
  - [MIWeave 协作技能](#miweave-协作技能)
  - [第一个实验](#第一个实验)
  - [准备自己的模型和数据](#准备自己的模型和数据)
  - [运行自己的实验](#运行自己的实验)
  - [结果与缓存](#结果与缓存)
- [设备与多卡](#设备与多卡)
- [文档导航](#文档导航)
- [参与贡献](#参与贡献)
- [许可证](#许可证)
- [致谢](#致谢)

## 项目特色

- **组合实验步骤：** 用 YAML 声明模型、数据、算子和输出引用，跨步骤复用中间结果。
- **11 类、64 个算子：** 覆盖激活采集、单元归因与筛选、方向构建、生成干预、权重编辑、
  探针训练和结果评估。
- **30 个方法目录、39 份配方配置：** 从 CAA、ROME、MEMIT、Knowledge Neurons、DoLa、
  ACDC、EAP 等方法开始，按任务调整资源与实验设置。
- **运行前预检：** 通过累计校验阶段检查配置结构、引用、资源、后端能力和运行时条件。
- **可追踪的结果与可复用的计算：** 保存运行清单和选定输出，在配置与资源匹配时复用兼容的步骤缓存。
- **多种执行方式：** 使用 toy 模型离线入门，通过 Transformers 或 TransformerLens 开展模型实验，
  显式配置设备与单机多卡策略。

具体接口、算法与当前执行边界见[算子目录](docs/operators/README_ZH.md)和
[实现限制汇总](docs/operators/current_limitations_ZH.md)。

## 支持的模型与后端

当前 Transformers 加载器和适配器识别以下模型家族。
通过 `environment.model.backend` 选择后端，通过 `environment.model.source` 指定模型。

| 模型家族或来源 | 后端 | 支持说明 |
|---|---|---|
| GPT-2、GPT-J、GPT-Neo | `transformers` | 因果语言模型；可用组件坐标取决于具体架构。 |
| Llama、Mistral | `transformers` | 因果语言模型，支持相应的分组查询注意力坐标。 |
| Phi、Gemma、Gemma 2、Qwen2 | `transformers` | 支持的架构标识为 `phi`、`gemma`、`gemma2`、`qwen2`。 |
| BERT | `transformers` | 用于掩码语言建模、激活分析与探针；因果生成算子需要其他模型家族。 |
| 本地 GPT-2 权重 | `transformer_lens` | 本地转换支持标准 GPT-2 层数与宽度组合；也提供内置小模型和显式配置 JSON 加载。 |
| 内置 toy 模型 | `toy` | 用于快速开始，无需下载模型权重即可演示实验流程。 |

模型加载与算子支持是两个层次：具体算子可能要求特定后端、组件、注意力实现或模型架构。
例如，Transformers 注意力图采集当前支持 Llama、Mistral 和 Phi。
使用前查看对应算子页，并对配置执行 `--phase output` 预检。

模型来源、tokenizer 继承与离线加载规则见[执行与资源说明](docs/execution_ZH.md#路径与资源)。

## 支持的方法与实验配方

可以从已有配方开始，也可以用独立算子组合新的实验。

| 研究任务 | 代表方法与入口 |
|---|---|
| 激活观测与统计 | [Massive Activations](reproduce/massive_activations/README_ZH.md)、[Systematic Outliers](reproduce/systematic_outliers/README_ZH.md)、[激活采集与二阶矩](docs/operators/README_ZH.md#observation) |
| 单元归因与筛选 | [Knowledge Neurons](reproduce/knowledge_neurons/README_ZH.md)、[Language-Specific Neurons](reproduce/language_specific_neurons/README_ZH.md)、[Safety Head Attribution](reproduce/safety_head_attribution/README_ZH.md) |
| 行为方向与干预 | [CAA](reproduce/caa/README_ZH.md)、[Activation Additions](reproduce/activation_additions/README_ZH.md)、[Refusal Direction](reproduce/refusal_direction/README_ZH.md)、[Persona Vectors](reproduce/persona_vectors/README_ZH.md) |
| 知识编辑 | [ROME](reproduce/rome/README_ZH.md)、[MEMIT](reproduce/memit/README_ZH.md) |
| 探针、解码与评估 | [Context Knowledge Probing](reproduce/context_knowledge_probing/README_ZH.md)、[LLMs Know](reproduce/llmsknow/README_ZH.md)、[DoLa](reproduce/dola/README_ZH.md)、[Grokking Progress Measures](reproduce/grokking_progress_measures/README_ZH.md) |
| 训练与电路发现 | [ReFT/LoReFT](reproduce/pyreft_loreft/README_ZH.md)、[方向干预训练](docs/operators/training/finetune_with_direction_intervention_ZH.md)、[ACDC](reproduce/acdc/README_ZH.md)、[EAP](reproduce/edge_attribution_patching/README_ZH.md) |

<details>
<summary>全部 30 个方法目录</summary>

| 方法 | 配方与准备说明 |
|---|---|
| ACDC | [acdc](reproduce/acdc/README_ZH.md) |
| Activation Additions | [activation_additions](reproduce/activation_additions/README_ZH.md) |
| Activation-Sharpness Decoding | [activation_decoding](reproduce/activation_decoding/README_ZH.md) |
| Bias Neurons | [bias_neurons](reproduce/bias_neurons/README_ZH.md) |
| Contrastive Activation Addition（CAA） | [caa](reproduce/caa/README_ZH.md) |
| Concept Depth | [concept_depth](reproduce/concept_depth/README_ZH.md) |
| Conditional Activation Steering（CAST） | [conditional_activation_steering](reproduce/conditional_activation_steering/README_ZH.md) |
| Context Knowledge Probing | [context_knowledge_probing](reproduce/context_knowledge_probing/README_ZH.md) |
| DoLa | [dola](reproduce/dola/README_ZH.md) |
| Edge Attribution Patching（EAP） | [edge_attribution_patching](reproduce/edge_attribution_patching/README_ZH.md) |
| False Refusal Mitigation | [false_refusal_mitigation](reproduce/false_refusal_mitigation/README_ZH.md) |
| Grokking Progress Measures | [grokking_progress_measures](reproduce/grokking_progress_measures/README_ZH.md) |
| H-Neurons | [h_neurons](reproduce/h_neurons/README_ZH.md) |
| Harmfulness–Refusal Separation | [harmfulness_refusal_separation](reproduce/harmfulness_refusal_separation/README_ZH.md) |
| Impact of Co-occurrence | [impact_of_cooccurrence](reproduce/impact_of_cooccurrence/README_ZH.md) |
| Knowledge Circuits | [knowledge_circuits](reproduce/knowledge_circuits/README_ZH.md) |
| Knowledge Neurons | [knowledge_neurons](reproduce/knowledge_neurons/README_ZH.md) |
| Language-Specific Neurons | [language_specific_neurons](reproduce/language_specific_neurons/README_ZH.md) |
| LLM Latent Language | [llm_latent_language](reproduce/llm_latent_language/README_ZH.md) |
| LLMs Know | [llmsknow](reproduce/llmsknow/README_ZH.md) |
| Massive Activations | [massive_activations](reproduce/massive_activations/README_ZH.md) |
| MEMIT | [memit](reproduce/memit/README_ZH.md) |
| Persona Vectors | [persona_vectors](reproduce/persona_vectors/README_ZH.md) |
| ReFT/LoReFT | [pyreft_loreft](reproduce/pyreft_loreft/README_ZH.md) |
| Refusal Direction | [refusal_direction](reproduce/refusal_direction/README_ZH.md) |
| ROME | [rome](reproduce/rome/README_ZH.md) |
| Safety Head Attribution | [safety_head_attribution](reproduce/safety_head_attribution/README_ZH.md) |
| Safety Neuron | [safety_neuron](reproduce/safety_neuron/README_ZH.md) |
| sNeuron-TST | [sneuron_tst](reproduce/sneuron_tst/README_ZH.md) |
| Systematic Outliers | [systematic_outliers](reproduce/systematic_outliers/README_ZH.md) |

</details>

39 份 YAML 描述实验配置。运行前需要准备模型、数据和资产，并替换 revision/checksum 占位值。
方法页说明当前实现范围；部分方法同时提供贴近原论文的实验方案（canonical）及仓库调整版本（repository variant）。
小规模运行用于检查流程；论文规模的结果需要对应的模型、数据与实验设置。

部分方法提供专用的[数据准备脚本](reproduce/README_ZH.md#准备工具与范围)，用于将指定的原始数据整理为实验所需格式。

## 环境要求

| 依赖 | 声明的版本范围 | 参考 CPU 环境 |
|---|---|---|
| Python | `>=3.11` | `3.11` |
| PyTorch | `>=2.6,<3` | `2.6.0` |
| Transformers | `>=4.57,<5` | `4.57.6` |
| TransformerLens | `==2.18.0` | `2.18.0` |
| NumPy | `>=1.26,<2` | `1.26.4` |
| PyArrow | `>=14,<26` | `25.0.1` |

完整依赖见 [pyproject.toml](pyproject.toml)，固定参考环境见
[CI 版本约束](.github/ci-constraints.txt)。下方安装命令面向 Linux CPU 环境。
toy 入门示例无需 GPU 或模型权重下载；真实模型的内存、显存需求取决于模型、序列长度、
算子与精度。加速器环境需要匹配的 PyTorch 和驱动，Ascend NPU 还需要兼容的 `torch_npu`。
具体设置见[设备与并行执行](docs/devices_ZH.md)。

## 开始使用

### 安装

从源码安装，可以同时获得示例数据、配方与资源工具：

```bash
git clone --branch main --single-branch https://github.com/ephuon/MIWeave.git
cd MIWeave
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . -c .github/ci-constraints.txt
```

已有 CUDA、NPU 或其他加速器环境时，使用与设备匹配的 PyTorch，
再运行 `python -m pip install -e .` 安装项目。
Python 软件包提供 `mi` 库与命令行入口；示例、资源脚本及文档由本 Git 仓库提供。

### MIWeave 协作技能

[MIWeave 协作技能](skills/miweave/SKILL.md)可帮助兼容的编程智能体复现论文、设计新算子，
以及排查配置或运行问题。请从此源码仓库复制完整的 `skills/miweave/` 目录，让工作流、参考资料和脚本一并安装。
请将 `/path/to/MIWeave` 替换为本地源码仓库路径，并使用智能体所配置的技能目录。以下命令使用
`.agents/skills`。

**在单个项目中安装**时，请在目标项目根目录执行以下命令。

```bash
mkdir -p .agents/skills
cp -R /path/to/MIWeave/skills/miweave .agents/skills/
```

如需**全局安装**以供多个项目使用，请执行以下命令。

```bash
mkdir -p "$HOME/.agents/skills"
cp -R /path/to/MIWeave/skills/miweave "$HOME/.agents/skills/"
```

请让智能体使用 `miweave` 技能，并提供待复现的论文、拟设计的算子，或出错的 YAML 和错误信息。
技能为外部项目内置了配方元数据和参考资料。查询脚本可在 Python 3.11 或更高版本中独立读取内置资料。
要查询当前环境中的算子，或使用 `mi` 验证并运行实验，请在当前 Python 环境中安装 MIWeave。
在外部项目中，算子设计工作流会生成算子规格卡，并说明如何在 MIWeave 源码仓库中实现该算子。

在目标项目中使用下列命令检查项目内安装。全局安装时请改用 `$HOME/.agents/skills` 下的脚本路径。

```bash
python .agents/skills/miweave/scripts/query_miweave.py env
```

### 第一个实验

先运行仓库提供的离线示例，了解 MI 如何把多个算子连接成一个实验。这个示例使用内置的
**toy 测试模型**和 **8 条带标签的文本**，无需下载模型权重，也不需要 GPU。

实验分为三个步骤：

| 步骤 | 算子 | 作用 |
|---|---|---|
| `capture` | `capture_activations` | 提取第 0 层最后一个有效 token 的激活向量。 |
| `probe` | `train_probe` | 用激活向量训练线性探针（分类器），并加入零输入对照。 |
| `information` | `compute_v_information` | 根据探针的预测结果计算信息评分。 |

这三个步骤依次使用前一步的输出：**文本 → 激活向量 → Probe 预测 → 信息评分**。
完整配置见 [experiment.yaml](examples/quickstart/experiment.yaml)。

安装后，从仓库根目录执行：

```bash
mi validate examples/quickstart/experiment.yaml --phase output
mi run examples/quickstart/experiment.yaml
```

第一条命令在运行前检查配置、数据和模型是否满足要求，成功时输出 `valid`；
第二条命令执行实验。运行完成后，命令行会报告 `run_id`、`manifest` 和 `cache_hits`。
本例的最终指标保存在 `examples/quickstart/runs/<run_id>/outputs/000.json`。
如何读取结果，以及为何重复执行可能更快，见下文[结果与缓存](#结果与缓存)。
示例的完整说明见[第一个实验](examples/quickstart/README_ZH.md)。

### 准备自己的模型和数据

完成第一个实验后，可以将内置模型和示例数据替换成自己的资源。

**准备模型。** 对于 MI 支持的本地 Hugging Face 模型，通常使用 `transformers` 后端。
模型目录应包含配置文件、完整权重和匹配的 tokenizer 文件，例如：

```yaml
environment:
  model:
    backend: transformers
    source: /path/to/local-model
```

`source` 是本地模型目录的路径；如使用 Hugging Face 模型 ID，则应指定固定的 `revision`。
默认只从本地文件或已有缓存加载，不会自动联网下载。部分 GPT-2 模型也可使用
`transformer_lens` 后端，但本地权重转换有额外限制。详见[模型准备](docs/resources_ZH.md#准备模型)
与 [ModelScope 镜像核验](docs/modelscope_snapshots_ZH.md)。

**准备数据。** MI 当前直接读取本地 JSON/JSONL 文件。JSONL 是每行一条 JSON 记录的格式。
例如：

```json
{"id":"a1","prompt":"signal A?","label":"A","task":"one"}
```

在 YAML 中指定文件位置及字段对应关系：

```yaml
environment:
  data:
    prompts:
      source: ./data/prompts.jsonl
      loader: jsonl
      fields: {id: id, input: prompt, label: label}
      groups: {task_id: task}
```

这里的 `fields` 表示：将原始数据中的 `prompt` 列作为算子需要的 `input` 字段，
并保留 `id` 和 `label`。`groups` 将原始 `task` 列映射为分组名 `task_id`。
**数据需要哪些字段，由使用它的算子决定**；不同实验不一定需要 `label` 或 `task`。

所有 YAML 中的本地相对路径都以 **YAML 文件所在目录** 为基准。
如果原始数据是 CSV、Parquet 或纯文本，需先转换为 JSON/JSONL。
详细字段要求、预分词输入和 token 区间规则见[资源准备](docs/resources_ZH.md)。

### 运行自己的实验

可以从已有的[实验配方](reproduce/README_ZH.md)开始，也可以复制第一个实验，修改模型、数据、步骤和参数。
例如，从仓库根目录创建独立实验目录：

```bash
mkdir -p my-study/data
cp examples/quickstart/experiment.yaml my-study/experiment.yaml
cp examples/quickstart/data/prompts.jsonl my-study/data/prompts.jsonl
```

然后编辑 `my-study/experiment.yaml`。如果要使用自己的资源，就按照上一节修改
`environment.model` 和 `environment.data`；如果要改变研究任务，就在
[算子目录](docs/operators/README_ZH.md)中选择算子并修改 `steps`。

每个步骤通过 `inputs` 获取数据或前面步骤的输出。例如：

```yaml
- id: probe
  operator: train_probe
  inputs:
    activations: $steps.capture.activations
```

`$steps.capture.activations` 的意思是：使用名为 `capture` 的步骤产生的 `activations` 结果。
算子的必填输入、参数和支持的模型，请查对应的算子说明；更换模型时，还需要核对层号和支持的组件。

修改后从仓库根目录检查并运行：

```bash
mi inspect my-study/experiment.yaml --resolved
mi validate my-study/experiment.yaml --phase output
mi run my-study/experiment.yaml
```

三条命令分别用于**查看解析后的配置和路径**、**在运行前检查配置与资源**、
**执行实验**。想从零编写完整 YAML，可按[配置教程](docs/usage_ZH.md)逐步操作。

### 结果与缓存

**以下功能适用于所有通过 `mi run` 执行的实验，不仅限于第一个实验。**

**结果保存。** 每次成功运行，MI 都会创建一个独立的结果目录：

```text
<output_dir>/
└── <run_id>/
    ├── manifest.json
    └── outputs/
        ├── 000.json
        └── ...
```

- `manifest.json`：本次运行的清单，记录配置、步骤执行状态与输出来源。
- `outputs/`：保存本次实验选定的结果；每个 JSON 文件包含结果类型（`artifact_type`）
  和实际数据（`payload`）等信息。

通过 YAML 顶层的 `outputs` **选择保存哪些结果**，通过
`environment.runtime.output_dir` **选择结果保存在哪个目录**。例如：

```yaml
environment:
  runtime:
    output_dir: ./runs

outputs:
  - $steps.information.metrics
```

上例仅展示相关字段，需放入完整实验配置中。没有指定 `output_dir` 时，
MI 默认使用 YAML 所在目录下的 `runs/<experiment.name>/`；相对路径均以 YAML 所在目录为基准。
运行结束时打印的 `manifest` 字段是本次清单的准确路径。
第一个实验的最终输出是 `MetricTable`，它的信息评分等数据位于 `payload` 中，
可以直接打开对应的 `outputs/000.json` 查看。

**自动缓存。** MI 会在执行**每个步骤**前检查是否有可复用的缓存；若配置、输入资源、
模型、实现版本和运行设置等条件相符，且缓存完整，就读取已有结果并跳过该步骤的计算。
这个机制对自己编写的实验同样生效，**无需手动开启**。

- 默认缓存目录为 YAML 所在目录下的 `.mi_cache/`，也可以通过
  `environment.runtime.cache_dir` 指定。
- `cache_hits` 表示本次运行复用了多少个步骤的缓存。
- 修改某个步骤的参数后，受影响的步骤可能重新计算，其他不受影响的步骤仍可能复用缓存。
- 部分运行时对象不支持缓存，不能保证每个步骤都能命中。

缓存用于减少重复计算，**不等于正式实验输出**。保存或分享结果时，
还应保留结果所引用的张量文件、派生模型等资源；不能只复制 `manifest.json`。
具体保存格式、来源信息和保留规则见[执行、结果与缓存说明](docs/execution_ZH.md#结果与缓存)。

## 设备与多卡

在 `environment.runtime` 中选择设备。例如，下面的片段选择第一张 CUDA 卡：

```yaml
environment:
  runtime:
    device: cuda:0
    dtype: float32
```

可配置设备名包括 `auto`、`cpu`、`cuda`、`npu`、`xpu`、`mps`，
实际可用性和算子支持取决于安装环境。单机 CUDA/NPU 数据并行需要在 YAML 中
显式设置 `runtime.parallel.mode: data_parallel` 和设备列表，仍用 `mi run` 启动。
完整设置和执行边界见[设备与多卡配置](docs/devices_ZH.md#单机多卡)。

## 文档导航

可通过可选的英文 [WebUI](docs/webui_ZH.md) 查看 token 激活和注意力。

可以浏览[文档索引](docs/README_ZH.md)，或按任务选择对应说明：

| 任务 | 文档 |
|---|---|
| 从头配置一个完整实验 | [配置教程](docs/usage_ZH.md) |
| 查询 YAML 字段和步骤引用 | [配置参考](docs/core_ir_ZH.md) |
| 选择算子、核对接口 | [算子目录](docs/operators/README_ZH.md) |
| 准备模型、数据与外部资产 | [资源准备](docs/resources_ZH.md) |
| 选择论文方法并准备输入 | [方法配方](reproduce/README_ZH.md) |
| 配置加速器与单机并行 | [设备与多卡](docs/devices_ZH.md) |
| 读取结果或排查校验、运行问题 | [执行、结果与排错](docs/execution_ZH.md) |
| 迁移配置或查询实现边界 | [版本兼容](docs/compatibility_ZH.md)、[当前限制](docs/operators/current_limitations_ZH.md) |

## 参与贡献

欢迎提交问题报告、改进文档、增加算子或实验配方。
报告问题时，尽量提供配置、错误输出、运行环境与最小复现示例。
可以提交 [Issue](https://github.com/ephuon/MIWeave/issues)，或按
[贡献指南](CONTRIBUTING_ZH.md)配置开发环境、执行检查并遵守兼容性要求。

## 许可证

MIWeave 采用 [MIT 许可证](LICENSE)。
外部模型权重、数据集和参考实现按各自的许可证使用。

## 致谢

MIWeave 基于 [PyTorch](https://github.com/pytorch/pytorch)、
[Transformers](https://github.com/huggingface/transformers)、
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)、
[PEFT](https://github.com/huggingface/peft) 和
[scikit-learn](https://github.com/scikit-learn/scikit-learn) 等项目构建。
感谢相关方法的研究者与上游实现维护者；各方法页提供参考实现与相关资源说明。
