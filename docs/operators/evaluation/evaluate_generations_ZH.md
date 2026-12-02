# `evaluate_generations`

[English](evaluate_generations.md) | [中文](evaluate_generations_ZH.md)

将生成文本与参考答案比较，计算确定性的答案准确率。

## 最小用法

generations.rows 用 record_id 对应 data；每条对应记录的 reference 必须是非空字符串或非空字符串数组。

**当前限制：** 这只是文本匹配；不做语义等价、分类或自由文本事实核验。 其他已确认限制见[汇总](../current_limitations_ZH.md)。

注册后端：`toy`、`transformers`。实际模型还须满足本页的数据、坐标和能力要求；toy 只适合流程核验。

以下是可放回[完整示例配置](../../../reproduce/activation_decoding/activation_decoding.yaml)的步骤片段。资源名、上游步骤和具体层号来自该配置；迁移到自己的任务时按本页规则调整。静态校验只验证声明，不保证所有运行时连接已实现。

<!-- operator-example -->
```yaml
- id: evaluate_answers
  operator: evaluate_generations
  inputs:
    generations: $steps.decode_with_sharpness.generations
    data: $env.data.questions
  params:
    case_sensitive: false
    strip_whitespace: true
    group_by:
    - benchmark
```

## 输入与输出

| 输入端口 | 接受类型 | 必填 | 填写方式 |
|---|---|---|---|
| `data` | `DatasetView` | 是 | `$env.data.<name>`；记录字段与区间见上文。 |
| `generations` | `GenerationTable` | 是 | `$steps.<id>.<output_port>`；检查下述实际 payload 要求。 |

| 输出端口 | 声明类型 | 是否固定输出 |
|---|---|---|
| `metrics` | `MetricTable` | 是；任务分支差异以下文为准 |

metrics 为 MetricTable，rows 含 group_values、record_count、sample_count、correct_count、accuracy；顶层为总体 accuracy/count。

输出引用为 `$steps.<id>.<port>`。仅引用当前任务或开关实际产生的端口。

## 模型影响

处理已有数据或产物，不更新语言模型权重。

## 常用参数

本表完整列出顶层参数。默认值是参数声明原值；`null` 的实际回退、别名、互斥组合及未实现项写在作用栏。省略与显式填写 `null` 不总是等价；未知字段会报错。

| 参数 | 类型与可行值 | 必填 / 默认值 | 作用 |
|---|---|---|---|
| `match` | `"exact"` / `"contains_any"` | `"exact"` | exact：生成文本与任一 reference 相等；contains_any：生成文本包含任一 reference 子串。 |
| `case_sensitive` | boolean | `true` | true 保留大小写；false 双方 casefold。 |
| `strip_whitespace` | boolean 或 null | `null` | 去除生成及 reference 两端空白；省略有效 true，不合并内部空白。 |
| `strip` | boolean 或 null | `null` | strip_whitespace 的兼容名称；同时非 null 时须一致。 |
| `group_by` | list[string] 或 null | `null` | 要统计的已声明 groups 别名列表；null 或 [] 统计总体。 |

## 高级用法（一般情况不需要）

### 执行规则与组合约束

使用 generated_text，缺失时退回 continuation；按每条生成样本判断，多个 return_index 各自计数。

### 源码位置

[src/mi/operators/evaluation/evaluate_generations/operator.py](../../../src/mi/operators/evaluation/evaluate_generations/operator.py)；[src/mi/operators/evaluation/evaluate_generations/params.py](../../../src/mi/operators/evaluation/evaluate_generations/params.py)；[src/mi/operators/evaluation/evaluate_generations/spec.py](../../../src/mi/operators/evaluation/evaluate_generations/spec.py)。
