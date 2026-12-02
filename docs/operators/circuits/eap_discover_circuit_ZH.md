# `eap.discover_circuit`

[English](eap_discover_circuit.md) | [中文](eap_discover_circuit_ZH.md)

利用边归因补丁分数筛选模型计算图中的电路。

## 最小用法

data paired clean/corrupted 单窗口且 token 长度相同；后端 toy 或 transformer_lens。scorer 须为可微 target_logit/logit_difference 对象，来源指纹（如有）匹配。

**当前限制：** metric_tokens 不能改变实际评分位置。显式坐标 edge 若含多个 head/port，建议填写唯一 id，默认 ID 只组合 component/layer，可能冲突。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformer_lens`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/edge_attribution_patching/eap_ioi_comparison.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: eap_top50
  operator: eap.discover_circuit
  inputs:
    data: $env.data.ioi_pairs
    scorer: $env.assets.ioi_logit_difference_gradient_scorer
  params:
    clean_member: clean
    corrupted_member: corrupted
    selection:
      mode: top_k
      k: 50
    graph:
      attention_inputs: split_qkv
      position_embeddings: omit
      features: component
      positions: shared
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `scorer` | `DifferentiableCircuitScorer` | 是 | `$env.assets.<name>`；对象结构见本页说明/完整配置。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `attributions` | `EdgeAttributionTable` | 是；任务分支差异以下文为准 |
| `circuit` | `CircuitGraph` | 是；任务分支差异以下文为准 |

circuit 为 CircuitGraph（选中 edge ID 数组、算法、candidate_graph_fingerprint）；attributions 为 EdgeAttributionTable，含所有边的 per_record_contributions、score、sender/receiver。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `clean_member` | string | 必填 | paired 干净侧别名。 |
| `corrupted_member` | string | 必填 | paired 破坏侧别名，必须不同于 clean_member。 |
| `objective` | `"scorer"` | `"scorer"` | 固定 scorer：对 scorer 指定的 logit 目标求 receiver 梯度。 |
| `metric_tokens` | 自定义结构（见说明） | `"last"` | 当前执行不读取此 Any 字段；目标恒取 clean 最后有效位置。 |
| `graph` | 自定义结构（见说明） | 必填 | 必填对象：可用显式 edges:[{id?,sender:{component,layer,...},receiver:{component,layer,...}}]；或 TransformerLens 的组件图对象，完整写法见下方。 |
| `score_reduction` | `"mean_absolute"` | `"mean_absolute"` | 固定 mean_absolute：先每记录求有符号边贡献，再对其绝对值跨记录平均。 |
| `selection` | 自定义结构（见说明） | 必填 | 当前只支持 {mode:top_k,k:正整数}；按分数降序，同分 edge ID 字典序。k 超边数返回全部；运行代码未保护负数切片，应自行保证 k>0。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐记录捕获 corrupted/clean sender 与 clean receiver 梯度，贡献=sum((corrupted_sender−clean_sender)×gradient_receiver)。sender delta 与 receiver gradient 必须同形状。排序后选前 k；不是路径积分或逐边真实剪枝验证。

TransformerLens 自动组件图示例：

```yaml
graph:
  attention_inputs: split_qkv
  position_embeddings: omit  # include 加位置嵌入 sender
  features: component
  positions: shared
selection: {mode: top_k, k: 20}
```

此路径 attention_inputs 只允许 split_qkv，features 只允许 component，positions 只允许 shared。graph 没有 edges 且未触发此路径时，实际退回各层 layer.input→layer.output 链边。

scorer：`{kind:target_logit,target_token_id:42}` 或 target_field 指向记录整数 ID；`{kind:logit_difference,positive_token_id:42,negative_token_id:43}`，也可 positive_field/negative_field 指向记录中的 ID 或可编码为单 token 的文本。target_logit 分支不会替你将任意 target 文本转为 ID。

### 方法参考

[*Attribution Patching Outperforms Automated Circuit Discovery*](https://arxiv.org/abs/2310.10348)；[`7124ef815b320383f2d29b0e2c2757075ed0c417`](https://github.com/Aaquib111/edge-attribution-patching/commit/7124ef815b320383f2d29b0e2c2757075ed0c417)；[`0cf6e462f39de232a021d3ee83984fdc1e5627ab`](https://github.com/Aaquib111/edge-attribution-patching/commit/0cf6e462f39de232a021d3ee83984fdc1e5627ab)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/circuits/eap/operator.py](../../../src/mi/operators/circuits/eap/operator.py)；[src/mi/operators/circuits/eap/params.py](../../../src/mi/operators/circuits/eap/params.py)；[src/mi/operators/circuits/eap/spec.py](../../../src/mi/operators/circuits/eap/spec.py)。
