# `finetune_with_direction_intervention`

[English](finetune_with_direction_intervention.md) | [中文](finetune_with_direction_intervention_ZH.md)

在训练前向中施加方向干预，同时微调 LoRA 适配器。

## 最小用法

data 每条含完整 prompt+目标文本的单窗口输入，以及恰好一个 target_span；可选 validation_data 同格式。direction 同模型同 tokenizer、匹配 hidden 宽度。需 peft 和可命中的 LoRA 模块。

**当前限制：** adapter.alpha 声明为正浮点，但当前传 PEFT 前转 int，建议填正整数以免截断；batch_size 当前无效。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/persona_vectors/persona_vectors.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: preventative_sft
  operator: finetune_with_direction_intervention
  inputs:
    data: $env.data.sft_records
    validation_data: $env.data.sft_validation
    direction: $steps.choose_evil_layer.direction
  params:
    target_layer: 19
    target_component: layer.output
    strength: 5.0
    tokens: all_valid
    schedule: every_training_forward
    adapter:
      type: lora
      rank: 32
      alpha: 64
      dropout: 0.0
      target_modules:
      - q_proj
      - k_proj
      - v_proj
      - o_proj
      - gate_proj
      - up_proj
      - down_proj
      bias: none
    epochs: 1
    learning_rate: 1.0e-05
    batch_size: 2
    gradient_accumulation_steps: 8
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `direction` | `ResidualDirection` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `model` | `ModelHandle` | 否 | 省略使用默认模型，或引用具名/前序派生模型。 |
| `validation_data` | `DatasetView` | 否 | `$env.data.<name>`；记录字段与区间见上文。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `model` | `ModelHandle` | 是；任务分支差异以下文为准 |
| `report` | `DirectionSteeredTrainingReport` | 是；任务分支差异以下文为准 |

model 为派生 ModelHandle；report 为 DirectionSteeredTrainingReport，含 epoch_losses、validation_loss、training/validation_records、adapter、optimizer_steps。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

在独立模型副本上修改权重或训练表示干预，返回派生 `model`；基础模型保留。具体持久行为见下方执行规则。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `target_layer` | integer；≥0 | 必填 | 施加训练方向的 block 层号。 |
| `target_component` | `"layer.input"` / `"layer.output"` | 必填 | layer.input 为 block 前；layer.output 为 block 后。 |
| `strength` | number | 必填 | 训练前向时加 direction 的有限乘数，不归一化方向；0 不施加方向。 |
| `tokens` | 自定义结构（见说明） | 必填 | 仅支持 all_valid 或 {mode:all_valid}、last/last_valid 字符串，或 {mode:span,field:区间名}。并非生成算子的所有 selector 都支持。 |
| `schedule` | `"every_training_forward"` | 必填 | 固定 every_training_forward，每条训练/验证前向施加方向。 |
| `adapter` | `DirectionAdapterParams` 对象（见嵌套定义） | 必填 | LoRA 对象：type:lora、rank、alpha、target_modules 必填，dropout/bias 见嵌套定义。 |
| `epochs` | integer；>0 | 必填 | 完整遍历训练记录次数；每个 epoch 随机洗牌。 |
| `learning_rate` | number；>0.0 | 必填 | LoRA 参数的 AdamW 学习率。 |
| `batch_size` | integer；>0 | `4` | 当前执行不读取此值；实际逐记录前向/反向，不能靠它改变显存批量。 |
| `gradient_accumulation_steps` | integer；>0 | `1` | 每此数量的记录累计一次更新；每条 loss 除以此数，末尾不足一组仍按此数缩放。 |
| `optimizer` | `"adamw"` | `"adamw"` | 固定 adamw；只训练 adapter 参数。 |
| `scheduler` | `"linear"` / `"constant"` | `"linear"` | constant 固定学习率；linear 按计划更新总数线性衰减至 0。 |
| `checkpoint_policy` | `"final_only"` | `"final_only"` | 固定 final_only，只返回训练结束模型，不做最佳验证 checkpoint 选择。 |

## 高级用法（一般情况不需要）

### 嵌套参数定义

#### `DirectionAdapterParams`

| 字段 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `type` | `"lora"` | 必填 | 固定 lora。 |
| `rank` | integer；>0 | 必填 | LoRA 低秩维度，正整数。 |
| `alpha` | number；>0.0 | 必填 | LoRA 缩放 alpha；当前传给 PEFT 前转 int，应填正整数避免截断。 |
| `dropout` | number；≥0.0；<1.0 | `0.0` | LoRA dropout 概率 [0,1)。 |
| `target_modules` | list[string] | 必填 | 要匹配的模型模块名后缀列表，例如 [q_proj,v_proj]；须与所用架构实际模块名一致。 |
| `bias` | `"none"` | `"none"` | 固定 none，不额外训练基础 bias。 |

### 执行规则与组合约束

克隆基础模型插入 LoRA，带方向干预计算 target_span 中 index>0 目标 token 的交叉熵。可选验证也在同方向下评分。结束移除临时 hook、合并 LoRA 并返回派生模型，后续推理不会自动继续施加训练方向。

### 源码位置

[src/mi/operators/training/finetune_with_direction_intervention/operator.py](../../../src/mi/operators/training/finetune_with_direction_intervention/operator.py)；[src/mi/operators/training/finetune_with_direction_intervention/params.py](../../../src/mi/operators/training/finetune_with_direction_intervention/params.py)；[src/mi/operators/training/finetune_with_direction_intervention/spec.py](../../../src/mi/operators/training/finetune_with_direction_intervention/spec.py)。
