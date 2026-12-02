# `capture_attention_maps`

[English](capture_attention_maps.md) | [中文](capture_attention_maps_ZH.md)

采集指定层的注意力 logits 或概率。

## 最小用法

data 普通 input，每条一个窗口；模型适配器必须支持请求的注意力捕获坐标。

**当前限制：** max 归约后的概率行通常不再和为 1，不能直接交给要求概率归一化的评分步骤。Transformers 支持模型加载不代表可捕获 post-RoPE logits。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/massive_activations/massive_activations.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: capture_layer3_attention_logits
  operator: capture_attention_maps
  inputs:
    data: $env.data.mmlu_prompt
  params:
    layers:
    - 2
    quantity: logits
    head_reduction: mean
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `maps` | `AttentionMapSet` | 是；任务分支差异以下文为准 |

maps 为 AttentionMapSet，payload.rows 每项含 record_id、layer、quantity、values、groups；logits 有 valid_mask，probabilities 有 source_dtype；payload.head_reduction 记录归约方式。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `layers` | list[integer；≥0] | 必填 | 非空、不重复的非负层号列表；不是 all 字面值。 |
| `quantity` | `"logits"` / `"probabilities"` | 必填 | logits 捕获 softmax 前分数并用 valid_mask 标出有效元素；probabilities 捕获 softmax 后注意力概率，保留 source_dtype。 |
| `head_reduction` | `"none"` / `"mean"` / `"max"` | `"none"` | none 保留 [head,query,key]；mean 在 head 维平均；max 在 head 维取最大值，后两者得到 [query,key]。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

真实模型通过适配器捕获注意力；toy 使用 layer.input 向量的缩放点积构造模拟注意力，只用于流程检查。无效 logits 保存为 null，不保存 JSON Infinity。

### 源码位置

[src/mi/operators/observation/capture_attention_maps/operator.py](../../../src/mi/operators/observation/capture_attention_maps/operator.py)；[src/mi/operators/observation/capture_attention_maps/params.py](../../../src/mi/operators/observation/capture_attention_maps/params.py)；[src/mi/operators/observation/capture_attention_maps/spec.py](../../../src/mi/operators/observation/capture_attention_maps/spec.py)。
