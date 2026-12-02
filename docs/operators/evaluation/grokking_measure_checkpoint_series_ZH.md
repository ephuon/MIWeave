# `grokking.measure_checkpoint_series`

[English](grokking_measure_checkpoint_series.md) | [中文](grokking_measure_checkpoint_series_ZH.md)

测量模加法模型各检查点的性能及 Fourier 学习进度。

## 最小用法

data 含整数运算数、target 与两种 split；checkpoints 为 {checkpoints:[{step,path或source,checksum}]}；fourier_basis 为正交 [modulus,modulus] matrix/values。

**当前限制：** restricted 与 trig 当前完全相同；fourier_neuron_energy 不是神经元表示能量。不要据参数名宣称完成了全部原论文表示分析。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/grokking_progress_measures/grokking_progress_measures.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: measure_grokking
  operator: grokking.measure_checkpoint_series
  inputs:
    data: $env.data.modular_addition
    checkpoints: $env.assets.mainline_checkpoints
    fourier_basis: $env.assets.mod113_fourier_basis
  params:
    operation: modular_addition
    modulus: 113
    input_fields:
    - a
    - b
    target_field: c
    split_group: split
    train_value: train
    test_value: test
    key_frequencies:
    - 14
    - 35
    - 41
    - 42
    - 52
    measures:
    - loss
    - accuracy
    - weight_l2
    - restricted_loss
    - restricted_accuracy
    - excluded_loss
    - excluded_accuracy
    - trig_loss
    - trig_accuracy
    - fourier_embedding_norm
    - fourier_neuron_energy
    - logit_frequency_coefficient
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `checkpoints` | `CheckpointSeriesManifest` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `fourier_basis` | `Asset` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `measures` | `ProgressMeasureTable` | 是；任务分支差异以下文为准 |

measures 为 ProgressMeasureTable，rows 含 checkpoint_step、checkpoint_checksum、measure、split、value。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

临时加载 checkpoint 到当前模型测量；结束或失败恢复原权重、梯度及训练状态。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `operation` | string | 必填 | 当前仅 modular_addition 可运行；其他字符串运行时报错。 |
| `modulus` | integer；>0 | 必填 | 模数/输出类别数，正整数；运算数和目标都应在 [0,modulus) 内。 |
| `input_fields` | list[string] | 必填 | 按模型输入 token 顺序排列的运算数字段名；直接作为 token IDs，不经文本 tokenizer。 |
| `target_field` | string | 必填 | 整数目标字段。 |
| `split_group` | string | 必填 | 训练/测试 split 字段或分组别名。 |
| `train_value` | string 或 integer 或 boolean | 必填 | 训练 split 的实际值，必须有记录。 |
| `test_value` | string 或 integer 或 boolean | 必填 | 测试 split 的实际值，必须有记录且应与训练值不同。 |
| `key_frequencies` | list[integer；≥0] | 必填 | 升序唯一频率，范围 1…floor((modulus−1)/2)，对应 Fourier cos/sin 列对。 |
| `measures` | list[string] | 必填 | 支持 loss/accuracy，以及 restricted_/trig_/excluded_ 前缀的 loss/accuracy；weight_l2、logit_frequency_coefficient、fourier_embedding_norm、fourier_neuron_energy。含义见下方。 |
| `embedding_component` | 自定义结构（见说明） | `{"component":"token_embedding.weight"}` | 当前执行不读取此选择器；自动从模型公开嵌入接口读取权重。 |
| `mlp_component` | 自定义结构（见说明） | `{"component":"mlp.post_activation","layer":0}` | 当前未读取；fourier_neuron_energy 实际计算 logits 的 Fourier 系数能量，不捕获 MLP。 |
| `unembedding_component` | 自定义结构（见说明） | `{"component":"unembedding.weight"}` | 当前未读取；不单独读取所指 unembedding。 |
| `compute_dtype` | `"float32"` / `"float64"` | `"float64"` | float32/float64 声明均接受，但当前 Fourier 计算固定 CPU float64，logits 先转 float32。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

校验 checkpoint step 严格递增、文件 SHA256，与模型 state_dict 严格加载。每个 checkpoint 用最后位置前 modulus 个 logits 计算各 split 指标；结束及失败恢复原 state_dict、梯度和训练状态。

checkpoint 相对路径以配置文件目录解析，checksum 为 SHA256（可带 sha256:）；支持 npz，或 torch weights_only state_dict/model_state_dict。

令 P 为 Fourier 常数列与所选频率列的正交投影：普通 loss/accuracy 用 logits；restricted_/trig_ 用 logits@P；excluded_ 用 logits−logits@P。weight_l2 为全部参数 L2 范数；logit_frequency_coefficient 为所选系数绝对均值；fourier_embedding_norm 为所选嵌入 Fourier 系数 L2 范数；fourier_neuron_energy 当前为所选 **logits** 系数平方均值。

### 源码位置

[src/mi/operators/evaluation/grokking/operator.py](../../../src/mi/operators/evaluation/grokking/operator.py)；[src/mi/operators/evaluation/grokking/params.py](../../../src/mi/operators/evaluation/grokking/params.py)；[src/mi/operators/evaluation/grokking/spec.py](../../../src/mi/operators/evaluation/grokking/spec.py)。
