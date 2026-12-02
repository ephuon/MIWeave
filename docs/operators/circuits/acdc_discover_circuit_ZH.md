# `acdc.discover_circuit`

[English](acdc_discover_circuit.md) | [中文](acdc_discover_circuit_ZH.md)

通过逐边因果剪枝发现保留指定行为的稀疏电路。

## 最小用法

真实图搜索使用 transformer_lens；data 为 paired，每侧单窗口，clean/corrupted 有效 token 等长。toy 仅是固定简化链图流程检查。

**当前限制：** 默认 split_qkv+omit+component+shared 图的末节点是 component:residual，而 input_output_paths 当前寻找 component:output，导致该组合的后处理可能删光边；当前请用 postprocess:none。toy 不实现 scorer/graph/metric_tokens 等完整真实后端语义。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/acdc.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: discover
  operator: acdc.discover_circuit
  inputs:
    data: $env.data.pairs
  params:
    clean_member: clean
    corrupted_member: corrupted
    threshold: 0.01
    postprocess: input_output_paths
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `scorer` | `Asset` | 否 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `circuit` | `CircuitGraph` | 是；任务分支差异以下文为准 |
| `decisions` | `EdgeDecisionTable` | 是；任务分支差异以下文为准 |

真实后端 circuit 为 CircuitGraph（nodes/candidate_edges/edges/discovery 及指纹）；decisions 为 EdgeDecisionTable，rows 含 current_loss、candidate_loss、effect、decision；toy circuit 使用 candidate_edges/kept_edges 的简化布局。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `clean_member` | string 或 null | `null` | paired 干净侧别名；真实后端即使 patch_source:zero 也需填写有效 clean_member。 |
| `corrupted_member` | string 或 null | `null` | paired 破坏侧别名；corrupted patch 必填且不同于 clean_member。 |
| `objective` | `"kl_divergence"` / `"scorer"` | `"kl_divergence"` | kl_divergence 比较干净/剪枝输出 KL(干净\|\|剪枝)；scorer 使用 target_logit 或 logit_difference 的负值作损失。 |
| `metric_tokens` | `"last"` / `"all_valid"` 或 integer；≥0 或 list[integer；≥0] 或 null | `"last"` | KL 的评分位置：last/all_valid 或非负实际有效序列索引/索引数组；不要填 null，当前执行会尝试遍历 null。scorer 分支固定末位置，不读取此参数。 |
| `patch_source` | `"corrupted"` / `"zero"` | `"corrupted"` | corrupted 使用破坏侧激活作为移除边的基线；zero 使用零值基线。真实后端仍要求带 clean_member 的 paired 布局。 |
| `threshold` | number；>0.0 | 必填 | 正阈值；候选删除造成的有符号 loss 增量严格 < threshold 则 prune，否则 keep；不取绝对值。 |
| `parent_order` | `ACDCParentOrderParams` 对象（见嵌套定义） | `{"head_index":"descending"}` | 对象 head_index:descending/ascending；当前真实图构造未用该值改变搜索顺序，只记录到输出。 |
| `postprocess` | `"none"` / `"input_output_paths"` | `"none"` | none 直接返回搜索保留边；input_output_paths 事后按输入→输出路径筛边，但默认 repository 图存在输出节点识别限制，见下方。 |
| `graph` | `ACDCGraphParams` 对象（见嵌套定义） | `{"attention_inputs":"split_qkv","position_embeddings":"omit","features":"component","positions":"shared"}` | 图构造对象：attention_inputs、position_embeddings、features、positions，完整定义见嵌套参数。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `ACDCGraphParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `attention_inputs` | `"split_qkv"` / `"combined"` | `"split_qkv"` | split_qkv 为 Q/K/V 各建接收节点；combined 合并注意力输入。 |
| `position_embeddings` | `"omit"` / `"include"` | `"omit"` | omit 不单列位置嵌入 sender；include 单独包含位置嵌入。 |
| `features` | `"component"` / `"individual"` | `"component"` | component 按组件建图；individual 按 residual 特征维展开。 |
| `positions` | `"shared"` / `"all_valid"` | `"shared"` | shared 图边跨 token 共享；all_valid 按有效位置展开，要求所有 clean 长度相同。 |

#### `ACDCParentOrderParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `head_index` | `"descending"` / `"ascending"` | `"descending"` | descending/ascending 声明 head 的倒序/正序；当前真实图实现只记录此值，不据此更改遍历。 |

### 执行规则与组合约束

维护已删除边，逐候选比较当前 loss 与再删除一条边后的 loss；候选顺序会影响结果，不是一次性按独立边评分排序。临时 TransformerLens hook 配置结束恢复。

scorer（仅 objective:scorer）Asset：`{kind: target_logit, target_field: target_id}` 从记录读取整数词表 ID；若 target_encoding:single_token_text，则将字段字符串编码为唯一 token。`{kind:logit_difference,correct_field:correct_id,incorrect_field:incorrect_id}` 读取两个整数 ID。实际损失取负 logit/负 logit 差。

positions:shared 让同一图边跨 token 共享；all_valid 按位置展开，要求所有 clean 序列等长。features:individual 按 residual 维展开，图可能很大。默认 repository 图的遍历固定，不受 parent_order 改变。

### 源码位置

[src/mi/operators/circuits/acdc/operator.py](../../../src/mi/operators/circuits/acdc/operator.py)；[src/mi/operators/circuits/acdc/params.py](../../../src/mi/operators/circuits/acdc/params.py)；[src/mi/operators/circuits/acdc/spec.py](../../../src/mi/operators/circuits/acdc/spec.py)。
