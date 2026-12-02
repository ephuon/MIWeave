# 如何配置实验

[English](usage.md) | [中文](usage_ZH.md)

第一次使用请先完成[安装](../README_ZH.md#安装)与 [toy 入门示例](../README_ZH.md#第一个实验)。
已有方法可从[实验配方](../reproduce/README_ZH.md)选取；自行组合实验时按本页操作。

从已明确的任务出发，按本页顺序配置。先选算子，再根据输入要求准备资源和填写 YAML。
下面的探针任务用于贯穿演示；自己的任务沿用这个填写顺序，选择自己的算子与数据。
每一步先完成对应草稿，再进入下一步；只查已选算子和当前缺少的字段，不要求通读全部文档。

## 1. 查能力概要，画出步骤图

在[算子能力概要](operators/README_ZH.md)中选算子，再打开相关算子页确认输入输出。
步骤图用端口连接，执行顺序与箭头一致。例如，任务是“用指定层的激活训练分类探针，
比较其与 zero-input 对照的信息量”：

```text
prompts ─→ capture.activations ─→ probe.predictions ─→ information.metrics
           capture_activations    train_probe          compute_v_information
```

这里的 capture、probe、information 是稍后填写的步骤 ID，点号后是输出端口。
三个算子分别见[采集激活](operators/observation/capture_activations_ZH.md)、
[训练探针](operators/probing/train_probe_ZH.md)、
[信息量](operators/probing/compute_v_information_ZH.md)。

完成本步：草稿中已确定必要的算子、连接顺序和最终输出；不确定某个连接时再查对应端口。

## 2. 填写 steps 之外的配置，准备资源

对自己的任务，先根据步骤图和所选算子的输入说明列出资源清单：

| 要确定的内容 | 去哪里查、填写到哪里 |
|---|---|
| 模型及其所需后端 | 算子页的适用条件；填 `environment.model` |
| 每份数据有哪些字段、类型及约束 | 消费该数据的算子页；准备 JSON/JSONL，填 `environment.data` 的路径与字段映射 |
| 输入来自文件还是前序输出 | 按步骤图区分；需要前序计算的结果无需额外准备文件 |
| 运行设备及结果保存位置 | YAML 配置文档；按需填 `environment.runtime` |
| 最终保存哪些结果 | 按步骤图的最终输出端口填 `outputs` |

按[资源准备](resources_ZH.md)准备实际文件，同时按[YAML 配置文档](core_ir_ZH.md)
填写 `schema_version`、`experiment`、`environment` 和 `outputs`。
然后再填写下一节的 `steps`。通常省略 tokenizer 和 assets 即可。

### 演示：准备探针任务

本页演示可以从仓库根目录复制现成模型声明与数据，保留相对位置：

```bash
cp -r examples/quickstart my-study
```

下面是 `my-study/experiment.yaml` 的配置骨架。`steps: []` 仅用于占位，
补齐下一节的步骤后才能校验、运行。`outputs` 已按步骤图指定最终结果。

<!-- guide-environment -->
```yaml
schema_version: mi.core/v1
experiment:
  name: quickstart
  description: Capture activations, fit a small probe, and report information scores
environment:
  model:
    backend: toy
    source: toy
    revision: builtin-v1
  data:
    prompts:
      source: ./data/prompts.jsonl
      loader: jsonl
      fields: {id: id, input: prompt, label: label}
      groups: {task_id: task}
  runtime:
    seed: 7
    device: cpu
    dtype: float32
    cache_dir: ./.mi_cache
    output_dir: ./runs
steps: []
outputs:
  - $steps.information.metrics
```

本例使用内置 toy 模型和已复制的 8 条数据，不需下载模型。数据的 `prompt`
映射为 `input`，`label` 是分类标签，`task` 映射为分组 `task_id`。
每个任务的每个类别至少两条记录；本例每类四条。

自己的实验按[资源准备](resources_ZH.md)准备模型和 JSON/JSONL 数据，再按
[YAML 配置](core_ir_ZH.md)填写对应来源、字段映射和运行设备。
通常省略 tokenizer 配置即可继承模型；仅在所选算子要求时准备额外资产。
所有 YAML 本地相对路径以 YAML 所在目录为基准。

完成本步：资源文件与字段已确定，配置文件中已保存全局部分和待补齐的 `steps`。

## 3. 逐步填写 steps

各算子页给出必需输入、参数及示例。将下面三个列表项按顺序填入 `steps`。
这些代码块是步骤片段，不能单独运行。

第一步从 `prompts` 采集第 0 层最后一个有效 token 的激活：

<!-- guide-step -->
```yaml
- id: capture
  operator: capture_activations
  inputs: {data: $env.data.prompts}
  params:
    components: [layer.output]
    layers: [0]
    tokens: {position: last}
```

第二步引用第一步的 `activations`，并训练 zero-input 对照。
`group_by` 使用数据配置中声明的分组名：

<!-- guide-step -->
```yaml
- id: probe
  operator: train_probe
  inputs: {activations: $steps.capture.activations}
  params:
    probe: linear
    group_by: task_id
    label_field: label
    controls: [zero_input]
    learning_rate: 0.05
    epochs: 100
```

第三步引用探针的 `predictions`，计算信息量。这里 `0.01` 是本示例显式选择的
概率平移；标准信息量计算使用默认值 `0`，具体定义见算子页。

<!-- guide-step -->
```yaml
- id: information
  operator: compute_v_information
  inputs: {predictions: $steps.probe.predictions}
  params: {probability_offset: 0.01}
```

默认模型会自动提供给需要它的步骤。引用规则见
[步骤与引用](core_ir_ZH.md#步骤与引用)，完整配置见[quickstart YAML](../examples/quickstart/experiment.yaml)。

完成本步：按连接顺序补齐每个步骤，最终输出引用指向实际启用的端口。

## 4. 校验、运行、查看结果

```bash
mi validate my-study/experiment.yaml --phase static
mi validate my-study/experiment.yaml --phase output
mi run my-study/experiment.yaml
```

`static` 先检查算子、参数和引用；`output` 继续检查资源、模型和输出条件，
可能加载模型。预检不执行实验步骤，也不创建缓存或结果目录。
`mi run` 会再次预检并执行。校验失败时，根据错误中的 `step_id`、`field_path`、
`record_id` 修正对应位置。

成功输出包含 `manifest`、`run_id` 和 `cache_hits`。本例结果位于
`my-study/runs/<run_id>/outputs/000.json`。清单 `manifest.json` 中的 `manifest["outputs"]` 将输出引用
映射到完整的 Artifact 序列化对象；每个对象的 `storage_location` 才是对应输出 JSON 文件的路径。
重复执行可能命中缓存。toy 模型的数值用于检查流程，
真实任务需换成对应模型和数据。

## 遇到具体问题时再查

| 问题 | 对应文档 |
|---|---|
| 全局字段、引用、默认值怎么填 | [YAML 配置](core_ir_ZH.md) |
| 模型、数据、预分词文件如何准备 | [资源准备](resources_ZH.md) |
| 某个算子的参数或结果字段是什么 | [算子目录及详细接口](operators/README_ZH.md) |
| 路径、token 坐标、缓存、结果读取或报错 | [执行、结果与排错参考](execution_ZH.md) |
| 基于现成方法准备实验 | [实验配方与数据准备状态](../reproduce/README_ZH.md) |

根据报错的具体步骤、字段和记录回查相应小节，修正后重新校验；无需重新通读全部文档。
