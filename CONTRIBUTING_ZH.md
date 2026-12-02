# 贡献指南

[English](CONTRIBUTING.md) | [中文](CONTRIBUTING_ZH.md)

日常使用请看 [README](README_ZH.md) 和 [使用指南](docs/usage_ZH.md)。
本页仅供修改代码或提交贡献时参考。

## 开发环境与检查

参考环境为 Python 3.11、CPU；从仓库根目录安装：

```bash
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,resources]" -c .github/ci-constraints.txt
```

提交前运行：

```bash
python -m pytest
ruff check .
python -m mypy src/mi
python -m build
python -m twine check --strict dist/*
python .github/scripts/check_distribution.py dist
```

默认测试使用离线小模型，不下载权重、不要求 GPU；CPU 多进程测试需要本地 socket。
硬件用例需匹配设备，不能通过删除断言或增加跳过让检查通过。

## 修改要求

- 配置、端口、参数、算法、模型状态和文档应一致；更新相关正例、反例和清理测试。
- 参数定义位于 `src/mi/operators/<category>/<operator>/params.py`，实现与声明分别位于
  同目录的 `operator.py`、`spec.py`；共享基础在 `operators/shared/`，避免重复定义。
- 拒绝未知配置和参数，不隐式猜测层、token 区间、资源或科学变体。
- 保持公共兼容导出；修改稳定行为时记录设计决策、兼容分析和版本决定，
  并提供迁移说明，具体要求见下文；用户可见行为见 [兼容性说明](docs/compatibility_ZH.md)。
- 不改写 `tests/fixtures/refactor_stage2/` 中的历史快照和映射来迎合实现。
- 移动 YAML 时保持资源、缓存和输出的实际解析目标。

提交说明写清楚问题、修改后的行为和验证结果。GitHub Actions 执行静态检查、
完整默认测试、构建及独立安装的命令行验证；不会自动发布软件包或提交论文实验。

## 兼容性与版本要求

兼容更新可增加可选字段或新算子，不改变已有字段的默认值。
受保护行为包括配置与引用、相对路径基准、层和 token 坐标、参数含义、端口类型、
累计校验、模型加载与修改、公共参数与资产、算子数值和状态恢复、结果来源与缓存、
派生模型 bundle、设备能力和单机多卡。移动文档或拆分源码目录本身不改变这些行为。

不兼容修改须提供迁移说明，并确定新的 Core 或 artifact schema 版本。
实现或缓存身份改变时更新相应实现版本，避免复用旧计算结果。
移除旧参数名称前完成兼容分析和明确的迁移政策；旧参数与规范名称的映射见
[用户兼容性说明](docs/compatibility_ZH.md#旧参数名称)。
记录设计决策、兼容性分析和版本决定，并同步更新测试及用户文档。
原有 `mi.operators.paper`、`mi.operators.params` 的兼容导出也需继续维护。

## 算子职责与共享结果

新增或拆分算子时，应有明确的独立操作、输入和可复用输出。
例如 `select_unit_score_contrast` 在两份同构分数表间做有序差分并立即筛选；
当前没有独立消费者需要保存完整差分表，不应仅为拆分步骤扩展公共资产结构。
`select_contrastive_direction` 的候选构造与筛选共享模型、目标、过滤后的数据和
候选张量，拆分时必须保持评分、过滤和来源一致，并考虑候选网格的保存成本。
`project_vocabulary` 需在同一模型身份下管理 final norm、output head 和临时全词表张量，
避免接入不兼容组件或保存不必要的完整词表分布。

模型运行中的捕获、坐标解析、干预与临时状态若共享一次 forward 或 generation，
拆分前需保证生命周期与异常清理完整。ACDC/EAP 的图状态、激活、梯度和 scorer
应使用一致的模型、数据及目标身份；长序列异常值统计应避免持久化完整激活。
投影计划应同时声明方向、目标和 schedule；文本分类 scorer 的模板、解析及
后处理应纳入同一身份。完整 residual writer 正交化要求预检全部 writer 及其别名，
不能用仅覆盖部分组件的参数增量代替；扩展公共参数坐标后再评估共享更新路径。

## 文档与检查记录

`docs/` 面向使用者，说明安装、资源准备、功能参数、运行、结果及故障处理。
会影响参数选择或结果解释的计算规则、支持范围和使用限制应保留在对应功能文档中。
开发环境、检查要求、设计约束和贡献流程放在本文件；实验专用准备步骤放在
`reproduce/<method>/README_ZH.md`。

GitHub Actions 在 push、pull request 和手动触发时执行检查。
构建检查核验安装包的依赖限制、元数据、许可与命令行入口，并在仓库外运行入门例子。
CI 在单独的虚拟环境中安装构建出的 wheel，并在仓库外执行入门示例。
该环境通过 `--system-site-packages` 和 `--no-deps` 复用 CI 已安装的依赖，不属于完全隔离的依赖安装测试。
网络下载保持证书校验。
在提交说明或检查结果中记录当次环境、命令和结果，历史测试数量、耗时与实验进度
无需作为用户文档单独维护。测试通过和小规模运行不代表论文规模效果已经验证。

## 文档语言与命名

用户文档成对维护：英文使用原 `.md` 文件名，中文在同目录使用 `_ZH.md` 后缀，例如 `usage.md` 和 `usage_ZH.md`。后缀统一大写，包括 `README_ZH.md`。
标题下方提供 `English | 中文` 切换链接。其他文档链接应保持当前语言，并使用目标页面实际的标题锚点。
修改时同步更新双语版本，保持参数名、默认值、可执行代码、配置值、样本数据、资源 revision、checksum 与实现限制一致。说明性注释和流程图应翻译，使英文示例可以独立阅读；多语言样本文本保留原值。双语版本使用英文占位符标识，并在正文说明替换方法。不翻译可执行标识符，不改变示例行为。
文档契约测试检查双语配对、链接、锚点、可执行示例及算子接口，并检查英文代码块中的解释性文字是否遗漏翻译。重命名后不保留旧文件名或锚点别名；改名时须同步更新仓库内的引用。
