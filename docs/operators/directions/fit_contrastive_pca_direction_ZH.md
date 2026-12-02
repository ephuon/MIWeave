# `fit_contrastive_pca_direction`

[English](fit_contrastive_pca_direction.md) | [中文](fit_contrastive_pca_direction_ZH.md)

对成对文本的激活进行 PCA，提取对比方向。

## 最小用法

data 使用 paired 正/负成员；canonical 分支按同一记录 ID 对齐两侧，每侧一个窗口。

**当前限制：** canonical 的 {mode:mean_valid}/{mode:all_valid} 都是选全部有效 token 后做每侧均值。ibm_cast 有独立输入与数值要求，详见下方兼容模式。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/conditional_activation_steering/conditional_activation_steering.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: fit_refusal_direction
  operator: fit_contrastive_pca_direction
  inputs:
    data: $env.data.refusal_pairs
  params:
    positive_member: refusal
    negative_member: comply
    component: layer.output
    layer: 15
    tokens:
      mode: last_valid
    method: pca_pairwise
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `diagnostics` | `DirectionFitTable` | 是；任务分支差异以下文为准 |
| `direction` | `ResidualDirection` | 是；任务分支差异以下文为准 |

direction 为一维 ResidualDirection；diagnostics 始终输出 DirectionFitTable，含 sample_count、explained_variance_ratio、singular_value；ibm_cast 还带 repository_fit 证据。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `positive_member` | string | 必填 | paired 数据中正侧的成员别名，对应 fields 映射后的字段名。 |
| `negative_member` | string | 必填 | paired 数据中负侧的成员别名；方向的正负号取决于正侧减负侧。 |
| `component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 为 block 前 residual；layer.output 为完整 block 后 residual。 |
| `layer` | integer；≥0 | 必填 | 从 0 开始的单个 block 层号。 |
| `tokens` | 自定义结构（见说明） | 必填 | 选择各侧的 token；完整写法见下方选择说明。 |
| `method` | `"pca_pairwise"` | 必填 | 固定为 pca_pairwise。 |
| `numeric_mode` | `"canonical"` / `"ibm_cast"` | `"canonical"` | canonical：float64 对称半差矩阵 SVD；ibm_cast：调用 IBM CAST 兼容拟合流程，遵循其模型精度、token reduction 和 PCA 次序。两者不自动互换。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

canonical 对每侧所选 token 平均，计算 d_i=pos_i−neg_i，构造 [d_i/2;−d_i/2] 后 SVD，取首右奇异向量。若更多配对在负侧投影较大则翻转符号；不是按均值差点积强制定向。

`tokens`/`token_selector` 使用本算子明确支持的选择方式：

| 填法 | 实际选择 |
|---|---|
| `{mode: last}` 或 `{mode: last_valid}` | 该输入最后一个 mask=1 的 token |
| `{mode: all_valid}` 或 `{mode: mean_valid}` | 全部有效 token；本算子随后按其算法做 token 归约 |
| `{mode: offset_from_end, offset: -2}` | 有效 token 倒数第 2 个；offset 必须为负整数，-1 是最后一个 |
| `{mode: span, field: answer_span}` | 数据命名区间内的全部有效 token |
| `{mode: span_end, field: answer_span}` | 该命名区间的最后一个有效位置 |

span/span_end 的 `field` 也接受 `span_field`；选择一种写法。字符串 `last`、
`last_valid`、`all_valid` 以及实际命名区间的字段名也可使用。每条输入只接受一个
编码窗口；paired 数据的两侧分别解析。区间及预分词坐标规则见
[数据与 token 区间](../../execution_ZH.md#数据与-token-区间)。这些写法不适用于所有
同名 token 参数，其他算子以各自的选择说明为准。

ibm_cast 拟合额外要求：Transformers Llama、单进程/不分片、default_batch_size:1、同设备同 float16/float32 参数；组件必须 layer.output 且不是最终 block。数据成员必须文本，special_tokens:tokenizer_default、padding:none、overflow:error；tokens 只接受 last/last_valid/all_valid/mean_valid（字符串或仅含 mode 的对象）。该分支使用模型原精度 token 平均与兼容 PCA，诊断保存原始激活和前向证据。

### 源码位置

[src/mi/operators/directions/fit_contrastive_pca_direction/operator.py](../../../src/mi/operators/directions/fit_contrastive_pca_direction/operator.py)；[src/mi/operators/directions/fit_contrastive_pca_direction/params.py](../../../src/mi/operators/directions/fit_contrastive_pca_direction/params.py)；[src/mi/operators/directions/fit_contrastive_pca_direction/spec.py](../../../src/mi/operators/directions/fit_contrastive_pca_direction/spec.py)。
