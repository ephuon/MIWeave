# 文档导航

[English](README.md) | [中文](README_ZH.md)

第一次使用先完成[安装](../README_ZH.md#安装)与[快速开始](../README_ZH.md#第一个实验)。

| 你要完成的任务 | 文档 |
|---|---|
| 从头配置或修改实验 | [如何配置实验](usage_ZH.md)：选算子、准备资源、填写 YAML、运行并读取结果 |
| 从已有方法开始 | [实验配方与准备状态](../reproduce/README_ZH.md)：方法入口、准备脚本和需要手工准备的资源 |
| 查具体算子接口 | [算子目录](operators/README_ZH.md)：输入输出、参数、实际算法和限制 |
| 查 YAML 字段、引用和默认值 | [YAML 配置](core_ir_ZH.md) |
| 准备模型、数据或外部资产 | [资源准备](resources_ZH.md) |
| 查设备或单机多卡设置 | [设备与多卡](devices_ZH.md) |
| 在浏览器查看 token 激活与注意力 | [模型内部观测界面](webui_ZH.md) |
| 查路径、token 坐标、结果格式、缓存或报错 | [执行、结果与排错](execution_ZH.md) |
| 迁移已有配置或旧参数 | [版本与兼容性](compatibility_ZH.md) |
| 修改代码并提交贡献 | [贡献指南](../CONTRIBUTING_ZH.md) |

配置教程负责操作顺序，算子页负责具体计算规则。静态校验不执行实验步骤；
累计 `output` 预检检查真实资源和模型条件，也不能代替论文规模的效果验证。
