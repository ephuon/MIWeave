# YAML 配置文档

[English](core_ir.md) | [中文](core_ir_ZH.md)

按[如何配置实验](usage_ZH.md)确定步骤后，用本页填写配置。
默认继承模型的 tokenizer，不需要额外资产时省略 `assets`。
未知字段和未知算子参数会被拒绝。

## 最小可运行配置

下面沿用[quickstart](../examples/quickstart/README_ZH.md)，以 toy 模型演示三个步骤。
复制时一起复制[数据文件](../examples/quickstart/data/prompts.jsonl)，保持相对路径。
`tokenizer: {source: inherit}` 可以直接省略；本例保留它以与仓库示例一致。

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
  tokenizer:
    source: inherit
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
steps:
  - id: capture
    operator: capture_activations
    inputs: {data: $env.data.prompts}
    params:
      components: [layer.output]
      layers: [0]
      tokens: {position: last}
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
  - id: information
    operator: compute_v_information
    inputs: {predictions: $steps.probe.predictions}
    params: {probability_offset: 0.01}
outputs:
  - $steps.information.metrics
```

这是完整配置。其余 YAML 代码块均为填写相应位置的片段。
安装与运行命令见[总指南](usage_ZH.md#4-校验运行查看结果)。

## 顶层字段

| 字段 | 必填 | 类型、可行值与默认值 |
|---|---|---|
| `schema_version` | 是 | 固定为 `mi.core/v1` |
| `experiment` | 是 | 对象；`name` 必填，1–128 字符；`description` 默认空字符串，最多 4096 字符；`tags` 默认 `[]`，最多 32 个不重复的 1–64 字符标签 |
| `environment` | 是 | 共享环境；`model` 和非空 `data` 必填 |
| `steps` | 是 | 非空步骤列表，按列表顺序执行；每个 `id` 唯一 |
| `outputs` | 是 | 非空、不重复的步骤输出引用列表 |

## 模型

常用本地 Transformers 模型：

```yaml
model:
  backend: transformers
  source: ./models/gpt-j
```

| `environment.model` 字段 | 必填 | 类型、可行值与默认值 |
|---|---|---|
| `backend` | 是 | `toy`、`transformers`、`transformer_lens` |
| `source` | 是 | 非空字符串：本地目录、模型 ID 或支持的 `builtin://` 来源；toy 使用 `toy` |
| `revision` | 条件必填 | 默认 `null`；远程模型要求固定版本，本地目录可省略 |

本地目录需要模型配置、权重和 tokenizer 文件，见[准备模型](resources_ZH.md#准备模型)。
远程模型默认只从本地缓存加载；下载或联网设置见高级部分。
后端能加载模型不代表所选算子支持该模型，按算子页的适用条件选择。

## 数据

`environment.data` 至少声明一个具名数据源。记录的具体字段由消费它的算子决定。

| `environment.data.<name>` 字段 | 必填 | 类型、可行值与默认值 |
|---|---|---|
| `source` | 是 | 非空本地文件路径，相对于 YAML 所在目录 |
| `loader` | 是 | `json` 或 `jsonl` |
| `fields` | 否 | 默认 `null`，保留原始字段；指定时为“算子字段 → 原始数据列名”的映射。未映射的原始字段被丢弃，但自动保留/生成的字段除外，见下文 |
| `groups` | 否 | 默认 `{}`，分组名 → 原始字段名；步骤的 `group_by` 等参数引用这里的分组名 |

指定 `fields` 后，未映射的原始字段会被丢弃，但 MI 仍确保 `id` 存在：
显式映射的 `id` 优先；否则保留原始记录的 `id`，没有原始 `id` 时按记录内容生成。
配置 `groups` 时会填充 `_groups`；`paired` 模式还会根据映射后的成员字段构造统一的 `input`。

```yaml
data:
  prompts:
    source: ./data/prompts.jsonl
    loader: jsonl
    fields: {id: id, input: prompt, label: label}
    groups: {task_id: task}
```

JSON/JSONL 每条记录为对象。建议提供唯一的字符串或整数 `id`；未提供时按内容派生。
数据格式和转换例子见[准备数据](resources_ZH.md#准备数据)。
字段映射不把 `a.b` 解释为嵌套对象路径；分组不自动建立样本配对关系。

## 常用运行设置

`environment.runtime` 整体可省略。算法参数放在步骤 `params` 中。

| 字段 | 默认值 | 类型与可行值 |
|---|---|---|
| `seed` | `0` | 整数，0–4294967295 |
| `device` | `auto` | `cpu`、`cuda`/`cuda:N`、`xpu`/`xpu:N`、`npu`/`npu:N`、`mps`；auto 自动选择可用设备 |
| `dtype` | `auto` | `auto`、`float32`、`float16`、`bfloat16` |
| `output_dir` | `null` | 输出目录；省略时为 YAML 目录下 `runs/<experiment.name>/<run_id>/` |
| `cache_dir` | `./.mi_cache` | 步骤缓存目录，相对于 YAML |

设备依赖见[设备说明](devices_ZH.md)。输出和缓存的保留规则见
[结果与缓存](execution_ZH.md#结果与缓存)。

## 步骤与引用

| `steps[]` 字段 | 必填 | 填写方法 |
|---|---|---|
| `id` | 是 | 唯一字符串，匹配 `^[A-Za-z_][A-Za-z0-9_.-]*$`；建议使用简单的字母、数字、下划线名称 |
| `operator` | 是 | [能力概要](operators/README_ZH.md)中的注册名称，点号是名称的一部分 |
| `inputs` | 否 | 默认 `{}`；端口名 → 引用或引用列表，取决于算子是否接受多个输入 |
| `params` | 否 | 默认 `{}`；按算子文档填写常量参数 |

| 可引用对象 | 写法 |
|---|---|
| 默认模型 | `$env.model` |
| 已声明的数据 | `$env.data.<name>` |
| 已执行步骤的输出 | `$steps.<step_id>.<output_port>` |
| 额外模型（按需） | `$env.models.<name>` |
| tokenizer（按需） | `$env.tokenizer` |
| 外部资产（按需） | `$env.assets.<name>` |

引用名称、端口必须存在，类型必须匹配；引用不转换类型。
只允许引用之前的步骤，不支持循环或条件分支。模型、tokenizer 和 runtime
会自动提供给需要它们的步骤；只有指定其他模型或派生模型时才显式填写对应模型端口。

```yaml
- id: edited_scores
  operator: score_continuations
  inputs:
    data: $env.data.edit_evaluation
    model: $steps.apply_edit.model
```

此片段依赖已声明的 `edit_evaluation` 和前序 `apply_edit.model`。
新模型必须显式传给后续评分；省略 `model` 使用的仍是默认环境模型。

## 最终输出

```yaml
outputs:
  - $steps.information.metrics
```

`outputs` 选择已定义的步骤输出进行持久化，不声明新端口，也不能直接引用环境资源。
未选为最终输出的中间结果仍可供后续步骤引用。结果 JSON 和来源清单的位置见
[运行与查看结果](usage_ZH.md#4-校验运行查看结果)。

## 高级用法（一般情况不需要）

### Tokenizer

通常省略 `environment.tokenizer`，默认继承模型的来源与版本。

| 字段 | 默认值 | 类型与可行值 |
|---|---|---|
| `source` | `inherit` | 继承模型，或本地路径/模型 ID；`null` 只适用于支持该状态的后端 |
| `revision` | `inherit` | 继承模型版本或指定固定版本 |
| `max_length` | `null` | 正整数；省略时使用后端上下文长度 |
| `padding_side` | `right` | `left`、`right` |
| `truncation_side` | `right` | `left`、`right` |

### 其他模型设置与额外模型

| 模型字段 | 默认值 | 可行值与作用 |
|---|---|---|
| `trust_remote_code` | `false` | 布尔；允许模型仓库自定义代码 |
| `config_overrides` | `{}` | 已知模型配置字段 → bool/int/float/string，取决于后端构造方式 |
| `attention_implementation` | `null` | `eager`、`sdpa`、`flash_attention_2`；仅 Transformers |
| `layer_norm_implementation` | `native` | `native`、BERT 专用 `legacy_tf`；非 native 仅 Transformers |

`environment.models` 默认 `{}`；各项使用与 `model` 相同的字段。
额外模型须与默认模型共享相同的已解析 tokenizer 指纹。

### 数据版本、配对与编码

| 数据字段 | 默认值 | 可行值与作用 |
|---|---|---|
| `revision` | `null` | 数据来源版本字符串 |
| `checksum` | `null` | `sha256:<64 hexadecimal digits>`，占位符表示 64 位十六进制摘要，用于验证源文件字节 |
| `split` | `null` | 版本记录；JSON/JSONL 加载器不据此筛选，不同 split 使用不同文件 |
| `pairing` | `null` | `{mode: paired, fields: [positive, negative]}` 或 `{mode: labeled, field: label}` |
| `tokenization.special_tokens` | `tokenizer_default` | `tokenizer_default`、`none` |
| `tokenization.padding` | `none` | `none`、`max_length` |
| `tokenization.overflow.mode` | `error` | `error`、`truncate`、`chunk` |
| `tokenization.overflow.overlap_tokens` | `0` | 非负整数；chunk 使用，须小于有效最大长度 |

paired 的两个不同字段在同一记录中，必须已映射；labeled 仅标记类别，不自动配对。
`groups` 的值可以是字符串、整数、布尔值。
普通文本编码处理 `input`；paired 分别编码两个成员。`target` 等字段由消费算子处理。
预分词的 `input_ids`、`attention_mask` 放在记录顶层，并显式保留字段映射，
不使用 `token_ids` loader。paired 的每个成员可分别提供文本、整数 ID 数组或
包含 `input_ids` 的对象；对象可附带该侧的 mask 和区间。预分词成员直接保留 IDs，
不重新分词；paired 记录不得同时填写顶层 IDs/mask。
完整字段规则见[成对预分词输入](resources_ZH.md#成对预分词输入)；
`score_model` 的旧 `text` 字段优先级见[普通预分词](resources_ZH.md#预分词数据与精确-token-预算)。
每条输入须满足所选算子的分块要求；
二阶矩等要求每条只有一个窗口，长文本应预先拆成独立记录。
精确 token 预算例子见[预分词数据](resources_ZH.md#预分词数据与精确-token-预算)。

### 外部资产

`environment.assets` 默认 `{}`。只有需要从文件加载模板、统计、方向或 scorer 时声明。

| 资产字段 | 必填 | 类型与默认值 |
|---|---|---|
| `kind` | 是 | 算子接受的类型字符串，例如 `ActivationSecondMoment`、`PromptTemplateSet` |
| `source` | 是 | 本地文件路径 |
| `revision` | 否 | 默认 `null`，来源版本字符串 |
| `checksum` | 否 | 默认 `null`，源文件 SHA-256 |

具体内容格式由消费算子定义，见[额外资产](resources_ZH.md#额外资产)。

### 其他运行设置

| runtime 字段 | 默认值 | 可行值与作用 |
|---|---|---|
| `default_batch_size` | `1` | 正整数 |
| `num_workers` | `0` | 非负整数 |
| `deterministic` | `false` | 布尔，请求确定性计算 |
| `allow_network` | `false` | 布尔，允许模型/tokenizer loader 联网；不自动下载数据 |
| `parallel` | `null` | `{mode: data_parallel, devices: [cuda:0, cuda:1]}`；同类型、不重复的设备列表，至少两个 |

多卡时 `runtime.device` 使用 `auto` 或不带索引的设备类型。生产设备为 CUDA/NPU；
CPU 索引用于测试。启动和合并规则见[设备与多卡](devices_ZH.md#单机多卡)。
兼容旧参数见[版本兼容](compatibility_ZH.md)。
