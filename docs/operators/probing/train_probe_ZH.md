# `train_probe`

[English](train_probe.md) | [中文](train_probe_ZH.md)

在激活上训练分类探针，并可训练 zero-input 对照。

## 最小用法

activations 的每个 task/component/layer/token_slot 坐标都需覆盖该 task 的全部记录，且该 slot 的 token_id/text 与 annotations 一致。可选 data 用同 ID 提供标签和划分。

**当前限制：** 不同 token 文本不能被默认为同一个可比 slot；显式 validation/test 当前不分开报告。此处不会修改语言模型参数。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../examples/quickstart/experiment.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: probe
  operator: train_probe
  inputs:
    activations: $steps.capture.activations
  params:
    group_by: task_id
    learning_rate: 0.05
    epochs: 100
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `activations` | `ActivationSet` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |
| `data` | `DatasetView` | 否 | `$env.data.<name>`；记录字段与区间见上文。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `predictions` | `ProbePredictions` | 是；任务分支差异以下文为准 |
| `probes` | `ProbeSet` | 否；启用条件见下文 |

probes 为 ProbeSet，items 含坐标、variant、classes、weights、bias；predictions 为 ProbePredictions，rows 含 variant、true_label、predicted_label、probabilities、true_label_log_probability。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `probe` | `"linear"` | `"linear"` | 固定 linear：带 bias 的线性分类器。 |
| `loss_input` | `"logits"` / `"probabilities"` | `"logits"` | logits 为标准 logits 交叉熵；probabilities 是兼容流程，将 softmax 概率再作为 CrossEntropyLoss 输入，不等同于标准交叉熵。 |
| `group_by` | string 或 null | `null` | 按激活行 group_values 的此键分别拟合独立任务；null 合并为一个任务。 |
| `label_field` | string | `"label"` | data 中的标签字段；无 data 时只允许 label，并从激活行读取。 |
| `batch_size` | integer；>0 或 null | `null` | torch_adam 的训练 batch；null 采用 runtime 默认 batch size。 |
| `learning_rate` | number；>0.0 | `0.0001` | 仅 torch_adam 学习率。 |
| `weight_decay` | number；≥0.0 | `0.0` | 仅 torch_adam 权重衰减，非负。 |
| `epochs` | integer；>0 | `15` | 仅 torch_adam 完整遍历训练集次数。 |
| `optimizer` | `"adam"` | `"adam"` | 固定 adam；sklearn 分支不使用。 |
| `train_fraction` | number；>0.0；<1.0 | `0.8` | 无 split_field 时按类别拆分的训练比例 (0,1)，每类至少两条记录以保留训练和测试。 |
| `split_field` | string 或 null | `null` | 显式划分需要可选 data 输入；不填 split 值列表时只接受 train/test。 |
| `train_values` | list[string 或 integer 或 boolean] 或 null | `null` | 显式训练值；与 validation_values/test_values 必须一起非空提供，三者不重叠。 |
| `validation_values` | list[string 或 integer 或 boolean] 或 null | `null` | 当前与 test_values 合并为同一评估集合，不做独立验证选参。 |
| `test_values` | list[string 或 integer 或 boolean] 或 null | `null` | 显式评估值；与 validation_values 合并输出。 |
| `solver` | `"torch_adam"` / `"liblinear"` / `"lbfgs"` | `"torch_adam"` | torch_adam 用 PyTorch Adam；liblinear/lbfgs 用 scikit-learn 逻辑回归。 |
| `max_iterations` | integer；>0 | `1000` | 仅 sklearn 最大迭代次数。 |
| `regularization_c` | number；>0.0 | `1.0` | 仅 sklearn 的 C；越小正则化越强。 |
| `zero_input_control` | boolean 或 null | `null` | 显式切换零输入对照；null 时由 controls 决定。 |
| `controls` | list[`"zero_input"`] 或 null | `["zero_input"]` | 默认 [zero_input] 额外训练全零特征模型；[] 或 null 关闭。与显式 zero_input_control 同时填写须一致。 |

## 高级用法（一般情况不需要）

### 训练规则

每个任务/组件/层/slot 分别训练 conditional 以及可选零输入对照，只对评估记录输出预测。随机划分按标签分层并由 step/task seed 决定；同一任务各坐标共享记录划分。

### 源码位置

[src/mi/operators/probing/train_probe/operator.py](../../../src/mi/operators/probing/train_probe/operator.py)；[src/mi/operators/probing/train_probe/params.py](../../../src/mi/operators/probing/train_probe/params.py)；[src/mi/operators/probing/train_probe/spec.py](../../../src/mi/operators/probing/train_probe/spec.py)。
