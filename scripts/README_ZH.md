# 公共辅助工具

[English](README.md) | [中文](README_ZH.md)

这里存放可以用于不同模型、数据和实验的辅助工具，目前提供
[`resources/download.py`](resources/download.py)，用于下载并校验文件或固定版本的模型。
完整命令见[资源工具说明](../docs/resources_ZH.md)。从仓库根目录运行：

```bash
python -m scripts.resources.download --help
```

各个论文实验专用的数据准备程序放在 `reproduce/<method>/prepare_data.py`，
与对应的说明和实验设置一起维护，入口见[实验目录](../reproduce/README_ZH.md)。
新增工具时，通用下载、转换等功能可以放在这里；只服务于某个实验的数据来源、
样本选择和处理规则应放在对应实验目录。

这些工具随 Git 仓库提供，不包含在单独安装的 Python 软件包中。
