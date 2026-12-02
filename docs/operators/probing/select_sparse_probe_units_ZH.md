# `select_sparse_probe_units`

[English](select_sparse_probe_units.md) | [中文](select_sparse_probe_units_ZH.md)

训练 L1 稀疏分类探针，并按系数筛选神经元。

## 最小用法

features 的 rows 含 record_id、layer、有限一维 values；data 提供同 ID 的类别和 split。各层特征宽度相同。需要 scikit-learn。

**当前限制：** 不能将任意拼接/降维后的特征索引当成原模型神经元；验证/测试参数当前只存在于声明。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/h_neurons/h_neurons.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: identify_h_neurons
  operator: select_sparse_probe_units
  inputs:
    features: $steps.compute_cett.features
    data: $env.data.probe_records
  params:
    class_field: probe_class
    positive_values:
    - hallucinated_answer
    negative_values:
    - faithful_answer
    - faithful_other
    - hallucinated_other
    split_field: split
    penalty: l1
    coefficient_rule: positive
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `features` | `CETTFeatureTable` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `predictions` | `ProbePredictions` | 是；任务分支差异以下文为准 |
| `probe` | `SparseUnitProbe` | 是；任务分支差异以下文为准 |
| `selection` | `NeuronSelection` | 是；任务分支差异以下文为准 |

probe 为 SparseUnitProbe（各层 coefficients/intercept）；predictions 为全部合格行的 probability、label、split；selection 为 NeuronSelection（mlp.post_activation、全局 layers）。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `class_field` | string | 必填 | 类别字段名，先查记录再查 groups。 |
| `positive_values` | list[string 或 integer 或 boolean] | 必填 | 映射到 1 的类别值列表。 |
| `negative_values` | list[string 或 integer 或 boolean] | 必填 | 映射到 0 的类别值列表；不在两列表中的记录被排除，避免与正类重叠。 |
| `split_field` | string | 必填 | 数据划分字段；只有 train_values 匹配的记录用于拟合。 |
| `train_values` | list[string 或 integer 或 boolean] | `["train"]` | 训练 split 值，每层训练集须同时含 0/1 两类。 |
| `validation_values` | list[string 或 integer 或 boolean] | `["validation"]` | 当前执行不读取此列表；不会执行验证选参。 |
| `test_values` | list[string 或 integer 或 boolean] | `["test"]` | 当前执行不读取此列表；预测对全部符合类别的特征行输出。 |
| `penalty` | `"l1"` | 必填 | 固定 l1，用稀疏逻辑回归系数选择单元。 |
| `regularization_c` | number；>0.0 | `1.0` | sklearn 逻辑回归 C，越小正则化越强。 |
| `solver` | `"liblinear"` / `"saga"` | `"liblinear"` | liblinear 或 saga，交给 sklearn LogisticRegression。 |
| `max_iterations` | integer；>0 | `1000` | sklearn 拟合最大迭代次数。 |
| `coefficient_rule` | `"nonzero"` / `"positive"` | 必填 | nonzero 保留所有非零系数；positive 只保留严格正系数。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

逐层训练二分类 L1 逻辑回归；不用 validation/test 选择超参数。每个特征维度被当作同索引神经元，因此输入必须已经具有该含义。

### 源码位置

[src/mi/operators/probing/select_sparse_probe_units/operator.py](../../../src/mi/operators/probing/select_sparse_probe_units/operator.py)；[src/mi/operators/probing/select_sparse_probe_units/params.py](../../../src/mi/operators/probing/select_sparse_probe_units/params.py)；[src/mi/operators/probing/select_sparse_probe_units/spec.py](../../../src/mi/operators/probing/select_sparse_probe_units/spec.py)。
