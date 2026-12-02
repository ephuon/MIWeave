# 执行、结果与排错参考

[English](execution.md) | [中文](execution_ZH.md)

本页按问题查询，不是配置实验前必须通读的教程。配置流程见[如何配置实验](usage_ZH.md)。

## 路径与资源

所有本地相对路径以 **YAML 所在目录** 为基准，包括数据、资产、模型本地路径、
`cache_dir` 和 `output_dir`，不随启动命令时所在的目录改变。例如：

```text
my-study/
├── experiment.yaml
└── data/
    └── prompts.jsonl
```

在 `experiment.yaml` 中填写 `source: ./data/prompts.jsonl`。移动 YAML 时，
需要调整相对路径，使其仍指向原资源。预检不自动下载或生成缺失文件。

当前内置模型后端为 `toy`、`transformers` 和 `transformer_lens`。
`toy` 可使用 `source: toy`；Transformers 可加载本地模型或固定 revision 的
Hugging Face 模型，也提供 `builtin://tiny-gpt2`、`builtin://tiny-bert`、
`builtin://tiny-llama` 等离线小模型。TransformerLens 提供
`builtin://tiny-tlens-gpt2`、固定配置 JSON 和支持的本地 GPT-2 加载方式。
小模型用于检查流程，不代表训练好的真实模型。

远程模型填写固定 `revision`；本地数据和资产建议填写
`checksum: sha256:<64 hexadecimal digits>`，其中占位符表示实际文件的 64 位十六进制摘要。示例中的 revision/checksum 占位值需替换。
资源下载和转换见 [资源工具](resources_ZH.md)。

默认 `allow_network: false`，模型加载只使用本地文件或已有缓存。
需要联网时显式设置 `environment.runtime.allow_network: true`。
允许模型仓库自定义代码另由 `environment.model.trust_remote_code: true` 控制，
与允许联网是两个独立设置。

`environment.models.<name>` 可声明额外基础模型，步骤通过
`$env.models.<name>` 引用。额外模型必须使用与默认模型相同指纹的 tokenizer；
普通资产文件不能充当模型输入。模型后端支持某个模型，并不表示每个算子
都支持该模型：例如 BERT 可用于激活采集和探针，不能用于要求因果生成的操作。

## 数据与 token 区间

`fields` 把数据列映射成算子使用的字段名。例如：

```yaml
fields:
  id: sample_id
  input: prompt_text
  label: category
```

优先在算子参数中使用这里声明的别名。`pairing: paired` 表示同一记录包含
两个输入；`pairing: labeled` 只按标签区分类别，不自动匹配两条记录。
需要逐样本对应时，按算子文档显式填写匹配参数。

Token 区间采用左闭右开的 `[start, end)`：`[2, 5]` 表示第 2、3、4 个 token。
边界必须为非布尔整数，并满足 `0 <= start < end` 和输入长度限制。
文本输入的 token 区间使用逻辑坐标，tokenizer 会处理特殊 token 和 padding
造成的位置偏移；已经提供 `input_ids` 的输入使用该序列的物理坐标。

当算子要求命名区间时，在数据中提供相应字段，并在参数中显式指定。
系统识别旧的 `_span` 字段和消费步骤声明的区间字段，不根据任意两个数字
推断区间，也不自动推断答案区间。`last` 表示 attention mask 为 1 的最后
一个 token；prompt 和生成区间分别处理。截断或分块后没有窗口完整包含
所需区间时，校验失败。

## 模型层与组件

层编号从 **0** 开始：第一个 Transformer block 为层 0，embedding 单独表示。
参考仓库的 `hidden_states[d]` 若表示第 d 个深度，`d >= 1` 对应 block
`d - 1`；不能把论文编号未经转换直接填入配置。DoLa 的 embedding 深度
使用字面值 `embedding`，具体参数见相应算子说明。

| 组件 | 含义 |
|---|---|
| `embedding.output` | embedding 输出，不属于第 0 个 block |
| `layer.input` | 进入 block 的 residual |
| `attention.output` | attention 输出投影之后、residual 相加之前 |
| `mlp.nonlinearity_output` | MLP 非线性之后、门控乘法之前 |
| `mlp.post_activation` | 进入 MLP 输出/down projection 的张量 |
| `mlp.output` | MLP 输出/down projection 之后、residual 相加之前 |
| `layer.output` | 完整 block 之后的 residual |

TransformerLens 图算子还可使用 `token_embedding.output`、
`position_embedding.output`、`attention.input`、`attention.head_result`、
`mlp.input`、`model.output` 等坐标。`attention.input` 的 `q`、`k`、`v`、
`combined` 由显式 port 区分；`combined` 不等同于 Q 输入。
组件和 head/feature/position 的支持情况由模型适配器及算子决定，
不支持时预检报错。模型内部的模块路径不是通用组件名称。

## 结果与缓存

顶层 `outputs` 选择需要保存的步骤结果；它与
`environment.runtime.output_dir`（保存目录）用途不同。例如：

```yaml
environment:
  runtime:
    cache_dir: ./.mi_cache
    output_dir: ./runs/my-study

outputs:
  - $steps.information.metrics
```

上例是配置片段，需放入含模型、数据和步骤的完整 YAML。
每次成功运行在 `output_dir` 下建立独立的 `run_id` 子目录：

```text
runs/my-study/<run_id>/
├── manifest.json
└── outputs/
    ├── 000.json
    └── ...
```

省略 `output_dir` 时，结果位于 YAML 目录下的
`runs/<experiment.name>/<run_id>/`。命令输出的 `manifest` 是本次清单的精确位置。
清单记录解析后的配置和路径、资源身份、实际运行环境、步骤状态、最终输出
及来源信息。输出按顶层引用顺序写入编号 JSON，清单保留引用与结果的对应关系。

`manifest["outputs"]` 是完整输出引用到结果对象的映射，值不是文件名字符串。
结果对象含 `artifact_type`、`payload`、`storage_location` 以及来源指纹；
`storage_location` 指向同一对象的编号 JSON 文件。以下读取本页探针示例的最终结果：

<!-- guide-read-result -->
```python
import json
from pathlib import Path

manifest_path = Path("runs/my-study/<run_id>/manifest.json")  # 换成运行返回的路径
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
artifact = manifest["outputs"]["$steps.information.metrics"]
payload = artifact["payload"]
```

也可直接读取 `outputs/000.json`，其顶层仍是结果对象，需要再取 `payload`。
`payload` 的字段由生产该结果的算子定义，不能只根据类型名称猜字段。
例如 `ResidualDirection` 的数值是 `payload.values`，`TokenScoreTable` 则是
`payload.rows` 中每条记录的 `nll` 数组；具体坐标与范围见对应算子页。

缓存用于重复执行相同步骤，默认目录是 YAML 目录下的 `.mi_cache/`。
能否复用取决于配置、资源身份、实现版本和结果完整性；文件损坏、版本不符
或不支持持久化的运行时对象不会作为有效缓存命中。多卡缓存还与 world size
隔离。`cache_hits` 表示本次从缓存取出的步骤数，不代表全部步骤重新计算。

运行结束后，若只想避免复用旧的步骤缓存，可在 YAML 中指定一个新的
`cache_dir`。保留结果时一并保留它引用的张量文件和派生模型 bundle；
这些文件可能存放在缓存目录中。只复制 `manifest.json` 不保证结果可再次加载。
确认不再需要某次结果及其依赖后，才能一起删除对应文件。

## 共享结果与数值设置

方向、激活、探针和权重更新记录模型、tokenizer、数据及坐标的来源。
跨步骤使用这些结果时保持来源兼容；需要比较两个模型的操作按算子文档
显式声明模型角色，不能只修改来源字段来绕过校验。
模型编辑和训练通过派生模型输出表达，临时 hook 和模型状态在执行结束或
异常时清理。具体永久修改、训练和清理范围见每个算子的说明。

探针预测的实际评估记录与完整训练来源是不同信息。
`select_probe_ranked_candidates` 检查候选记录是否与预测域的内容、ID 和顺序
相符；不能把较小评估集当作与完整训练集相同的数据域。

注意力概率输出的 `source_dtype` 表示捕获时的真实精度。
离线注意力评分据此验证低精度舍入误差，不重新归一化概率。
不要自行修改该字段来让无效数据通过校验；没有精度元数据的旧数据仍使用
严格校验。详细规则见 [捕获注意力](operators/observation/capture_attention_maps_ZH.md)
与 [注意力异常评分](operators/evaluation/score_attention_outliers_ZH.md)。

Transformers 的 `dtype: auto` 保留加载后参数的精度。
`attention_implementation` 显式选择 attention 实现；
`layer_norm_implementation: legacy_tf` 是 BERT 专用的旧公式兼容设置，
默认 `native`。其他后端拒绝这些 Transformers 专用设置。
论文/参考仓库的数值变体需要按算子说明显式选择，不根据模型名称自动启用。

## 错误与常见处理

错误以 JSON 给出，包含 code、phase，并在适用时标明步骤、字段和记录。
先处理最早阶段报告的问题，再重新校验。

| 情况 | 处理方式 |
|---|---|
| `MI-PARAM-001` | 删除未知参数或改用算子文档中的参数名 |
| `MI-PARAM-002` | 补齐缺失的必填参数 |
| `MI-PARAM-003` | 检查类型、范围、枚举和参数组合；字符串数字不会自动转成数值 |
| 资源不存在或 checksum 不符 | 按 YAML 目录确认路径，核实文件内容及对应摘要 |
| 不支持的后端、组件或层 | 使用该算子支持的模型，并填写模型实际存在的坐标 |
| `MI-RUNTIME-002` | 检查显式选择的设备及其驱动/框架环境；不会自动退回 CPU |
| 区间越界或截断 | 核对 token 坐标和长度设置，准备能完整保留所需区间的数据 |

字段、默认值和兼容名称以当前配置/算子参数模型为准；版本兼容说明见
[兼容性](compatibility_ZH.md)。

## 运行与校验

校验按 parse → static → resolve → capability → dataset → runtime → output 累积进行。
分别检查语法、算子与引用、资源、后端能力、数据、真实模型编码及输出条件。
`mi inspect CONFIG.yaml --resolved` 展示解析后的配置和路径，但不检查文件是否存在。
使用 `mi validate CONFIG.yaml --phase resolve` 检查资源是否存在，或使用 `--phase output` 执行更完整的预检。
预检通过不保证科学结论或正式实验所需的内存、磁盘充足。
