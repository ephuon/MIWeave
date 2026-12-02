# `capture_activations`

[English](capture_activations.md) | [中文](capture_activations_ZH.md)

采集指定组件、层和 token 位置的模型激活。

## 最小用法

data 普通记录含 input；paired 记录需用 input_member 指定成员。探针所需 label 应保留或另向 train_probe 传入标签数据。

**当前限制：** scope 字段虽可填 input/prefill/generated，当前采集实现不读取它，始终对提供的完整输入前向采集。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../examples/quickstart/experiment.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: capture
  operator: capture_activations
  inputs:
    data: $env.data.prompts
  params:
    components:
    - layer.output
    layers:
    - 0
    tokens:
      position: last
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `activations` | `ActivationSet` | 是；任务分支差异以下文为准 |
| `diagnostics` | `ActivationDiagnostics` | 否；启用条件见下文 |

activations.payload.rows 按记录、组件、层、选中 token 排列，含 record_id、component、layer、token_index、token_slot、token_id、token_text、values/vector、label、group_values/groups、annotations。token_slot 在 last 选择时为 last，否则从 0 编号。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `components` | list[`"embedding.output"` / `"layer.input"` / `"mlp.input"` / `"attention.output"` / `"mlp.nonlinearity_output"` / `"mlp.post_activation"` / `"mlp.output"` / `"layer.output"`] | 必填 | 公共组件列表：embedding.output 为词嵌入；layer.input/output 为 block 前/后；mlp.input 为 MLP 实际输入；attention.output、mlp.output 为各子层 residual 写回前输出；mlp.nonlinearity_output 为非线性后、门控乘法前；mlp.post_activation 为输出投影输入。 |
| `layers` | `"all"` 或 list[integer；≥0] | `"all"` | all 或不重复非负层号列表；embedding.output 独立于 block 层号，只采集一次。 |
| `tokens` | `TokenSelectorParams` 对象（见嵌套定义） 或 null | `null` | null 或空选择对象时有效选择为 last；其余结构见下方 token 选择说明。 |
| `token_selector` | `TokenSelectorParams` 对象（见嵌套定义） 或 null | `null` | tokens 的兼容名称；与 tokens 必须二选一，不能同时提供，即使值相同。 |
| `token_annotations` | list[string] | `[]` | 要复制到各激活行的原始列表字段名；每条记录列表长度等于最终选中的 token 数，元素只能是标量或 null。 |
| `input_member` | string 或 null | `null` | paired 数据的成员别名；普通单输入通常省略。 |
| `label_value` | string 或 integer 或 boolean 或 null | `null` | 非 null 时覆盖每条输出的 label；省略时复制数据 label。 |
| `emit_diagnostics` | boolean | `false` | true 额外输出 row_index 和 float32 激活矩阵 sidecar；false 只输出 ActivationSet。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `TokenSelectorParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"last"` / `"span"` / `"all_valid"` 或 null | `null` | last 取最后有效 token；span 取命名区间；all_valid 取全部有效 token；null 与其他字段组合解析，实际支持范围以本页规则为准。 |
| `field` | string 或 null | `null` | mode:span 的命名区间字段；必须在数据中声明。 |
| `position` | `"last"` / `"all"` 或 null | `null` | last 取所选范围最后位置；all 保留全部位置；具体组合优先级见本页。 |
| `scope` | `"input"` / `"prefill"` / `"generated"` 或 null | `null` | 声明可选 input/prefill/generated；本页相关采集实现未据此切换执行阶段。 |

### 执行规则与组合约束

每条记录执行一次只读前向，捕获所有目标组件和层。输出向量转 float32；结束或失败清理 hook。

TokenSelectorParams：`{mode: last}` 或 `{position: last}` 取最后有效 token；`{mode: all_valid}` 或 `{position: all}` 取全部有效 token；`{mode: span, field: answer_span, position: all}` 取命名区间，position:last 取区间末尾。span 的 position 省略时取 all。field 只允许与 mode:span 一起使用，且必须存在于数据。避免同时填写互相矛盾的 mode/position；当前实现的判断顺序是 span → all_valid/position:all → last。

### 方法参考

[*Exploring Concept Depth: How Large Language Models Acquire Knowledge and Concept at Different Layers?*](https://aclanthology.org/2025.coling-main.37/)；[`4902d58365f7cdc603cfe71c0b627dfbcd1a1125`](https://github.com/Luckfort/CD/commit/4902d58365f7cdc603cfe71c0b627dfbcd1a1125)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/observation/capture_activations/operator.py](../../../src/mi/operators/observation/capture_activations/operator.py)；[src/mi/operators/observation/capture_activations/params.py](../../../src/mi/operators/observation/capture_activations/params.py)；[src/mi/operators/observation/capture_activations/spec.py](../../../src/mi/operators/observation/capture_activations/spec.py)。
