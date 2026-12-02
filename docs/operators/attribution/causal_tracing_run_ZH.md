# `causal_tracing.run`

[English](causal_tracing_run.md) | [中文](causal_tracing_run_ZH.md)

破坏事实主体表示并恢复局部激活，测量事实回忆的因果效应。

## 最小用法

data 含 input、subject、target；subject 在文本中可唯一定位，target 是严格单 token 接续，且干净模型的最后位置 greedy 预测必须等于 target。

**当前限制：** 此路径按文本重新编码 input/subject/target，不消费数据预先生成的成对或分块布局。不能将任意模型不认识的事实用于此追踪。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../tests/golden/causal_tracing.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: trace
  operator: causal_tracing.run
  inputs:
    data: $env.data.facts
  params:
    replicas: 2
    noise:
      mode: absolute
      value: 0.5
    layers:
    - 0
    tokens: subject_last
    window_size: 1
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `trace` | `CausalTraceTable` | 是；任务分支差异以下文为准 |

trace 的 payload.records 保存 input_ids、input_tokens、subject_span、target_token_id、clean_probability、corrupted_probability 和 scans；每个 scan 含 token/layer 坐标、真实恢复层区间、概率及 indirect_effect。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

读取模型或临时干预前向，不持久更新语言模型权重。具体数值及执行范围见下方。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `replicas` | integer；≥1；≤128 | `10` | 每条事实使用的独立加噪副本数；另保留一个干净副本。范围 1–128。 |
| `noise` | `CausalTracingNoiseParams` 对象（见嵌套定义） | `{"mode":"relative_embedding_std","value":3.0}` | 对象；mode=relative_embedding_std 时 std=value×本次所有事实主体 embedding 元素的总体标准差；absolute 时 std=value。value 必须正数。 |
| `components` | list[`"state"` / `"mlp"` / `"attention"`] | `["state","mlp","attention"]` | state 恢复单层 block 输出；mlp 恢复 MLP 输出；attention 恢复 attention 输出。可选多个，不重复。 |
| `layers` | `"all"` 或 integer；≥0 或 list[integer；≥0] | `"all"` | all、一个非负层号，或不重复层号列表。指定要扫描的恢复中心层。 |
| `tokens` | `"all_valid"` / `"subject_last"` 或 list[integer；≥0] | `"all_valid"` | all_valid 扫描输入全部有效位置；subject_last 只扫描主体最后位置；非负整数数组指定当前 tokenizer 布局的实际位置，必须有效且不重复。 |
| `window_size` | integer；>0 | `10` | mlp/attention 围绕中心层恢复的窗口宽度，边缘截短；state 始终只恢复一层。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `CausalTracingNoiseParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `mode` | `"relative_embedding_std"` / `"absolute"` | `"relative_embedding_std"` | relative_embedding_std 用主体 embedding 元素总体标准差的 value 倍；absolute 直接用 value 作噪声标准差。 |
| `value` | number；>0.0 | `3.0` | 正噪声尺度；与 mode 共同定义标准差。 |

### 执行规则与组合约束

在主体 embedding 上加高斯噪声，使用同一批噪声比较破坏与恢复后的目标概率。indirect_effect=恢复概率−破坏概率，不除以干净与破坏概率之差。

### 源码位置

[src/mi/operators/attribution/causal_tracing/operator.py](../../../src/mi/operators/attribution/causal_tracing/operator.py)；[src/mi/operators/attribution/causal_tracing/params.py](../../../src/mi/operators/attribution/causal_tracing/params.py)；[src/mi/operators/attribution/causal_tracing/spec.py](../../../src/mi/operators/attribution/causal_tracing/spec.py)。
