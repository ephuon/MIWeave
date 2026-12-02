# 第一次运行

[English](README.md) | [中文](README_ZH.md)

这个例子用随仓库提供的 toy 模型和 8 条 JSONL 数据，演示三个步骤：
采集第 0 层最后一个有效 token 的激活，训练标签探针，输出信息评分报告。
它不下载模型权重、不需要 GPU，也不是论文复现实验。

先按 [仓库安装说明](../../README_ZH.md#安装) 安装，然后从仓库根目录执行：

```bash
mi validate examples/quickstart/experiment.yaml --phase output
mi run examples/quickstart/experiment.yaml
```

预检成功输出 `valid`。首次运行会显示步骤进度，最后输出类似：

```json
{"cache_hits": 0, "manifest": ".../examples/quickstart/runs/<run_id>/manifest.json", "run_id": "<run_id>"}
```

结果保存在 `examples/quickstart/runs/<run_id>/`：

```text
manifest.json
outputs/
    000.json
```

`000.json` 是最终的信息评分报告，`manifest.json` 记录配置、步骤和输出来源。
数值用于演示流程，不作为真实模型的科学结论。重复运行可能复用
`examples/quickstart/.mi_cache/`；命令输出的 `cache_hits` 表示复用步数。

## 改成自己的实验

数据中 `prompt` 是输入文本，`label` 是探针标签，`task` 是分组字段，`id` 必须唯一。
复制整个示例目录，保留 YAML 与 `data/prompts.jsonl` 的相对关系，再修改模型、
数据、层和算子参数。真实模型应按 [模型和资源说明](../../docs/execution_ZH.md#路径与资源)
填写来源及版本，并先通过完整预检。

完整配置见 [experiment.yaml](experiment.yaml)，数据见 [prompts.jsonl](data/prompts.jsonl)。
字段说明见 [配置参考](../../docs/core_ir_ZH.md)，其他方法见 [算子索引](../../docs/operators/README_ZH.md)。
