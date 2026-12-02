# `reft.train_intervention`

[English](reft_train_intervention.md) | [中文](reft_train_intervention_ZH.md)

训练 LoReFT 表示干预，并构建可供后续步骤使用的模型。

## 最小用法

data 每条为完整 prompt+completion 单窗口，且恰好一个 prompt_span；prompt 后至少一个 completion token。应使用无 padding 的连续布局。模型后端须 toy/transformers。

**当前限制：** share_across_positions/dropout 当前不改变行为；short_prompt_policy 声明的 paper_balanced_truncate 与当前前缀优先截断规则不同。drop_last 的调度总步数仍按原记录数估算，实际学习率轨迹可能受截断影响。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/pyreft_loreft/pyreft_loreft.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: train_loreft
  operator: reft.train_intervention
  inputs:
    data: $env.data.instruction_train
  params:
    layers:
    - 15
    rank: 4
    positions:
      prefix_count: 0
      suffix_count: 1
      short_prompt_policy: paper_balanced_truncate
    epochs: 100
    learning_rate: 0.004
    batch_size: 10
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `intervention` | `RepresentationIntervention` | 是；任务分支差异以下文为准 |
| `model` | `ModelHandle` | 是；任务分支差异以下文为准 |

intervention 为 RepresentationIntervention，含每层 rotation/learned_source/bias、positions、epoch_losses；model 为带持久 LoReFT overlay 的派生 ModelHandle，可直接给支持该 overlay 的生成/评分消费。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

在独立模型副本上修改权重或训练表示干预，返回派生 `model`；基础模型保留。具体持久行为见下方执行规则。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `method` | `"loreft"` | `"loreft"` | 固定 loreft：训练低秩仿射表示干预。 |
| `component` | `"layer.output"` | `"layer.output"` | 固定 layer.output。 |
| `layers` | list[integer；≥0] | 必填 | 非空、不重复的非负 block 层号数组。 |
| `rank` | integer；>0 | 必填 | 低秩维度，正整数且不超过 hidden size。 |
| `positions` | `ReFTPositionsParams` 对象（见嵌套定义） | `{"prefix_count":1,"suffix_count":1,"short_prompt_policy":"paper_balanced_truncate"}` | 对象 prefix_count/suffix_count 指定 prompt 两端干预 token 数；至少一个正；见嵌套定义。 |
| `share_across_positions` | boolean | `false` | 当前执行未读取；每层只有一个共享 overlay，true/false 都不会为每个位置训练独立参数。 |
| `dropout` | number；≥0.0；<1.0 | `0.0` | 当前执行未读取，不向 overlay 注入 dropout。 |
| `epochs` | integer；>0 | 必填 | 训练记录完整遍历次数。 |
| `learning_rate` | number；>0.0 | 必填 | overlay AdamW 学习率。 |
| `batch_size` | integer；>0 | `4` | 当前不控制前向批量，实际逐记录训练；仅在 drop_last:true 时决定截去多少尾部记录。 |
| `gradient_accumulation_steps` | integer；>0 | `1` | 多少条记录累计一次参数更新；末组不足仍按完整 accumulation 除 loss。 |
| `weight_decay` | number；≥0.0 | `0.0` | AdamW 权重衰减。 |
| `adam_beta1` | number；>0.0；<1.0 | `0.9` | Adam 一阶动量系数 (0,1)，须小于 beta2。 |
| `adam_beta2` | number；>0.0；<1.0 | `0.999` | Adam 二阶动量系数 (0,1)。 |
| `adam_epsilon` | number；>0.0 | `1e-08` | Adam 数值稳定正量。 |
| `warmup_ratio` | number；≥0.0；<1.0 | `0.0` | 计划更新步数中的 warmup 比例 [0,1)，向下取整成 warmup 步数。 |
| `lr_scheduler` | `"linear"` | `"linear"` | 固定 linear，先 warmup 再线性衰减。 |
| `max_grad_norm` | number；>0.0 | `1.0` | 每次更新前梯度裁剪的最大范数。 |
| `shuffle` | boolean | `true` | true 每 epoch 按派生种子洗牌；false 沿用记录顺序。 |
| `drop_last` | boolean | `false` | true 将每 epoch 记录数裁成 batch_size 的整倍数；若全被裁掉报错。当前仍逐条处理。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `ReFTPositionsParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `prefix_count` | integer；≥0 | `1` | prompt 首端干预数，非负，与 suffix_count 不可都为 0。 |
| `suffix_count` | integer；≥0 | `1` | prompt 尾端干预数，非负；当前与前缀重叠部分去重。 |
| `short_prompt_policy` | `"paper_balanced_truncate"` | `"paper_balanced_truncate"` | 只声明 paper_balanced_truncate；当前训练位置实际以前缀优先裁剪，再补未重叠尾部，不是均衡分配。 |

### 执行规则与组合约束

冻结基础模型，只训练每层 overlay。训练干预位置取 prompt 前 prefix_count 个，再取尾 suffix_count 个并去重，短 prompt 时前缀优先截断。损失覆盖 prompt.end 之后的全部物理位置，不通过 target_span 再裁剪。

### 方法参考

[*ReFT: Representation Finetuning for Language Models*](https://arxiv.org/abs/2404.03592)；[`dafd0995a366d7b47160a337dcc388eda7431821`](https://github.com/stanfordnlp/pyreft/commit/dafd0995a366d7b47160a337dcc388eda7431821)。当前实现支持范围以本页为准。

### 源码位置

[src/mi/operators/training/reft/operator.py](../../../src/mi/operators/training/reft/operator.py)；[src/mi/operators/training/reft/params.py](../../../src/mi/operators/training/reft/params.py)；[src/mi/operators/training/reft/spec.py](../../../src/mi/operators/training/reft/spec.py)。
