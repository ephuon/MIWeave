# 模型内部观测界面

[English](webui.md) | [中文](webui_ZH.md)

根据已完成实验的 manifest 观测基础模型。英文界面对选中原始样本重新采集状态，不回放保存张量，也不执行原实验步骤。

## 安装与启动

在仓库根目录的 MIWeave 环境执行：

```bash
python -m pip install -e ".[webui]"
mi validate examples/quickstart/experiment.yaml --phase output
mi run examples/quickstart/experiment.yaml
mi webui --manifest /absolute/path/to/manifest.json
```

使用运行命令输出的 manifest 路径；不传 `--manifest` 时在页面填写。路径属于服务所在机器。quickstart 使用内置 toy 模型，无需下载或 GPU，注意力数值为合成数据。观测实际模型时，使用受支持模型实验生成的 manifest。

默认地址为 `http://127.0.0.1:7860`，可传 `--host`、`--port`、`--device`。远程服务器可转发本地端口：

```bash
ssh -N -L 7860:127.0.0.1:7860 user@server
```

服务共享一个用户的模型和选择状态，无身份认证或会话隔离，适合本地使用或 SSH 转发。

## 查看输出

在顶栏的 **Open experiment** 中填写 manifest 路径，在侧栏选择数据集、样本及配对成员，点击 **Collect**。通过标签切换输出视图，通过数字网格选择层和 head，编号从零开始。展开 **Values** 可查看完整向量数值。

悬停查看完整有符号向量；点击固定，再次点击或按 Esc 解除，也支持 Tab 和 Enter/空格。颜色表示整体强度 RMS，不等于重要性或内部 MLP 神经元得分。注意力视图悬停选择 query，固定后可悬停 key 查看权重；排除遮罩位置，保留有效零权重。

**Attention weights** 同时展示所选层和 head 的完整热力图：行是 query 位置，列是 key 位置。悬停单元格查看 token 和权重，点击固定该 query 并联动详情，按 Esc 解除。色阶固定为 0–1；遮罩位置留空，有效的零权重显示为白色。

切换视图复用内存张量；**Change input** 保留当前结果，**Resume inspection** 返回结果。选择其他输入或点击 **Reset** 释放结果。切换实验释放模型，不向实验目录保存观测张量。

原文对齐采用经 ID 核验的 offsets，否则回退原生 token 片段。中文、特殊 token、padding 和截断保留真实布局；预分词配对成员保留独立 ID、mask 和 span，不重建原文或重新编码。

## 资源与限制

原 YAML 可以不存在，但 manifest 中已解析的模型和数据路径必须可访问。检查模型及 tokenizer 身份，验证声明的数据 checksum；未声明时提示无法核验与原实验一致性。选择后数据改变需要重新打开。

沿用原实验的网络和远程代码策略。默认使用记录设备，多设备实验取首个设备，也可用 `--device` 覆盖；精度和资源身份仍须匹配。不提供跨机器资源路径映射。

Transformers 的受支持 Llama、Mistral、Phi 适配器可采集注意力；TransformerLens 提供激活视图，toy 注意力为合成数据。注意力由临时 eager 模式单独 forward 采集，随后恢复设置，与激活采集可能存在数值差异。

仅观测基础模型和原始输入，不包含编辑或训练后模型、干预、生成期状态、A/B 对比及多分块输入。全层激活和受支持的全部 head 保留在内存，注意力存储随序列长度平方增长，大模型应选择短样本。
