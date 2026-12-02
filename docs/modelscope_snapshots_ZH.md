# 固定 ModelScope 镜像

[English](modelscope_snapshots.md) | [中文](modelscope_snapshots_ZH.md)

使用 ModelScope 镜像准备模型时，可用[文件清单](modelscope_snapshots.json)
核对下面四个模型的来源、必需文件和全部 36 项逐文件 SHA-256。
选择需要的模型，下载文件后按下方示例检查内容是否与清单一致。

| 清单键 | ModelScope 仓库 | 镜像来源版本 | 文件数 |
|---|---|---|---|
| `model.llama2_7b` | `shakechen/Llama-2-7b-hf` | `master` | 9 |
| `model.llama2_7b_chat` | `shakechen/Llama-2-7b-chat-hf` | `master` | 9 |
| `model.llama3_8b` | `LLM-Research/Meta-Llama-3-8B` | `master` | 10 |
| `model.gptj_6b` | `AI-ModelScope/gpt-j-6b` | `v1.0.1` | 8 |

`model_revision` 是实验配置使用的模型身份；`source_revision` 是原镜像下载时使用的
分支或标签。两者不能互换，尤其不能把模型身份的 40 位 revision 当作 ModelScope
仓库的 commit。`master` 和标签自身不保证内容不变，固定内容由 `file_sha256` 定义。
本清单保存历史可核验来源，不承诺镜像当前仍能提供这些字节。

下载清单中的全部文件后，从仓库根目录执行以下校验，将模型键和本地目录改为实际值：

```python
import json
from pathlib import Path
from scripts.resources.download import verify_checksum

models = json.loads(
    Path("docs/modelscope_snapshots.json").read_text(encoding="utf-8")
)["models"]
spec = models["model.llama2_7b"]
local_model = Path("reproduce/models/llama2-7b")
for filename, checksum in spec["file_sha256"].items():
    verify_checksum(local_model / filename, checksum)
print("All pinned model files verified")
```

文件缺失或任一哈希不符时不得将该目录视为此固定模型，也不要直接用新哈希替换旧清单。
请使用独立模型目录，避免混入其他版本的权重或 tokenizer。全部校验通过后，将 YAML 的
模型 `source` 显式设为该本地目录（相对于 YAML 文件），并保留对应的模型身份 revision。
Hugging Face 下载工具的 `model` 子命令不接受 ModelScope 仓库或这份镜像清单。
