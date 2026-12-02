# 资源准备

[English](resources.md) | [中文](resources_ZH.md)

通常只需准备模型和数据。先按[算子文档](operators/README_ZH.md)确认所需的数据字段，
再按本页准备文件，填入[YAML 配置](core_ir_ZH.md)。
命令中的相对路径以当前工作目录为基准；YAML 的相对路径以 YAML 所在目录为基准。

## 准备模型

第一次检查流程可直接使用 `backend: toy, source: toy`，无需下载。
真实实验通常使用已有的本地 Transformers 模型目录：

```yaml
environment:
  model:
    backend: transformers
    source: ./models/gpt-j
```

这是配置片段。模型目录需要匹配版本的 `config.json`、完整权重及其分片索引
（若分片），以及 tokenizer 配置与词表。保留下载目录结构，通常无需单独声明 tokenizer。
直接使用模型 ID 时必须填写固定 revision；默认离线加载已有缓存。

没有本地模型时，从仓库根目录下载固定快照。
运行前将 `COMMIT_SHA` 替换为实际固定的 40 位十六进制 commit 哈希：

```bash
python -m scripts.resources.download model EleutherAI/gpt-j-6B my-study/models/gpt-j --revision COMMIT_SHA
```

工具会下载模型和 tokenizer 运行文件并校验快照。然后在 `my-study/experiment.yaml`
中填 `source: ./models/gpt-j`。算子支持的后端和模型条件见对应算子页；
设备安装要求见[设备说明](devices_ZH.md)。

## 准备数据

当前直接加载本地 JSON/JSONL。JSONL 每行一条对象，JSON 为对象列表或单个对象。
字段由消费算子决定；建议每条提供唯一字符串或整数 `id`。

以 quickstart 的激活探针任务为例：

```json
{"id":"a1","prompt":"signal A?","label":"A","task":"one"}
{"id":"b1","prompt":"signal B?","label":"B","task":"one"}
```

这里只展示字段；训练探针要求每个任务的每类至少两条记录，
完整的 8 条数据见[示例文件](../examples/quickstart/data/prompts.jsonl)。
保存到 `my-study/data/prompts.jsonl`，在 YAML 中声明：

```yaml
environment:
  data:
    prompts:
      source: ./data/prompts.jsonl
      loader: jsonl
      fields: {id: id, input: prompt, label: label}
      groups: {task_id: task}
```

`fields` 将算子使用的记录字段名映射到原始数据列名，左边为算子字段，右边为原始数据列名。
指定 `fields` 后，未映射的原始字段会被丢弃，但自动保留或生成的字段除外：
显式映射的 `id` 优先；否则保留原始记录的 `id`，没有原始 `id` 时按记录内容生成。
配置 `groups` 时会填充 `_groups`；`paired` 模式还会根据映射后的成员字段构造统一的 `input`。
不要把字段映射当作文本处理或嵌套字段查询。

例如，下列原始记录：

<!-- mapping-source -->
```json
{"id":"a1","prompt":"Hello","unused":123}
```

使用以下字段映射片段：

<!-- mapping-config -->
```yaml
fields: {input: prompt}
```

规范化后得到以下记录。未映射的 `unused` 字段被丢弃，原始 `id` 仍被保留：

<!-- mapping-result -->
```json
{"input":"Hello","id":"a1"}
```

编辑数据、成对文本、参考答案等的具体字段与约束见消费算子页。

### 从已有数据转换

CSV、Parquet、纯文本或原始 benchmark 先转换为 JSON/JSONL。例如 CSV：

```python
import csv
import json
from pathlib import Path

with Path("source.csv").open(encoding="utf-8", newline="") as source:
    with Path("prompts.jsonl").open("w", encoding="utf-8") as target:
        for row in csv.DictReader(source):
            # 按目标算子要求选择、转换字段；CSV 数字和布尔列初始都是字符串。
            record = {"id": row["id"], "prompt": row["text"], "label": row["label"]}
            target.write(json.dumps(record, ensure_ascii=False) + "\n")
```

上例对应有 `id,text,label` 列的 CSV；不是所有任务通用的数据转换协议。
确认记录非空、ID 唯一、字段类型及标签/配对要求，再用
`mi validate CONFIG.yaml --phase output` 检查真实文件及模型编码条件。

## 高级用法（一般情况不需要）

### 预分词数据与精确 token 预算

需要精确控制二阶矩统计的 token 数时，使用与模型相同版本的 tokenizer，
把 IDs 直接写入每条记录的顶层 `input_ids`。`attention_mask` 可省略（默认全 1）；
显式填写时只有值为 1 的位置进入二阶矩统计。每条记录不超过上下文长度，
保留文档边界，长文档按固定规则切分，最后一条按剩余预算截断。
不要把后续预算重新分词或重新切块，以免改变已有 token 的上下文。

下面是可加入数据准备脚本的函数；`documents` 是固定顺序的文本迭代器，
`tokenizer` 是从同一模型目录加载的 Hugging Face tokenizer：

<!-- token-budget-function -->
```python
def budget_records(documents, tokenizer, budget, max_length=2048):
    if budget <= 0 or max_length <= 0:
        raise ValueError("budget and max_length must be positive")
    records, remaining = [], budget
    for document in documents:
        ids = tokenizer.encode(document, add_special_tokens=False)
        for start in range(0, len(ids), max_length):
            block = ids[start:start + min(max_length, remaining)]
            if not block:
                continue
            records.append({
                "id": f"block-{len(records)}",
                "text": tokenizer.decode(block),
                "input_ids": block,
                "attention_mask": [1] * len(block),
            })
            remaining -= len(block)
            if remaining == 0:
                assert sum(sum(r["attention_mask"]) for r in records) == budget
                return records
    raise ValueError("corpus contains fewer tokens than the requested budget")
```

此例明确不添加 BOS/EOS；严格复现时按协议选择是否添加特殊 token，并将其计入预算。
例如原始语料为每行含 `text` 的 `wikipedia.jsonl`，调用上述函数并保存：

```python
import json
from pathlib import Path
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("./models/gpt-j", local_files_only=True)
with Path("wikipedia.jsonl").open(encoding="utf-8") as source:
    documents = (json.loads(line)["text"] for line in source if line.strip())
    records = budget_records(documents, tokenizer, budget=32768)
with Path("statistics_32768.jsonl").open("w", encoding="utf-8") as target:
    for record in records:
        target.write(json.dumps(record, ensure_ascii=False) + "\n")
```

把实际输出路径填写到数据 `source`，再显式保留预分词字段：

```yaml
fields:
  id: id
  input: text
  input_ids: input_ids
  attention_mask: attention_mask
```

上述映射选择 `input`、`input_ids` 等原始字段；前述自动处理 `id`、`_groups` 及 paired `input` 的规则仍适用。
普通单输入布局直接使用这些 IDs，
不重新编码映射为 `input` 的文本。`score_model` 有一个兼容旧数据的顶层 `text` 分支：
若仍保留名为 `text` 的字段，会优先编码它而跳过 ID 布局；预分词评分请采用上述显式映射，
不要额外保留顶层 `text`。消费算子要求 `input` 时，即使提供 IDs 也必须保留该字段。

对二阶矩步骤设置 `sample_size: null`，
使用文件全部记录，运行后核对输出 `token_count` 等于预算。
各层使用同一数据文件；预算指每层参与统计的 token 数。
`sample_size` 限制的是记录数，不能直接当 token 预算。
现有统计算子暂存激活，大预算仍需评估内存，精确预算本身不减少该开销。

### 成对预分词输入

paired 的每个成员可以是文本、整数 ID 数组，或包含 `input_ids` 的对象；两侧可混用。
文本按原规则分词；ID 数组/对象直接建立各自的 token 布局，不经 decode/encode，
不自动添加 BOS/EOS、padding，也不截断或分块。超过 tokenizer 的 `max_length` 报错。

例如，一条记录的一侧使用数组，另一侧显式提供 padding mask：

```json
{"id":"pair-1","left":[1,8,9],"right":{"input_ids":[1,10,9,0],"attention_mask":[1,1,1,0]}}
```

数据声明片段（放入 `environment.data`，不是完整实验配置）：

```yaml
pairs:
  source: ./data/pairs.jsonl
  loader: jsonl
  fields: {id: id, left: left, right: right}
  pairing: {mode: paired, fields: [left, right]}
```

成员数组默认 mask 全 1。成员对象可提供 `attention_mask`、`special_token_mask`，
二者长度须与该成员 IDs 一致，值须为整数 0/1；IDs 必须是非空、非负整数数组，不接受布尔值。
每侧至少有一个有效 token，两侧长度与 mask 可以不同。使用 `input_member` 或正/负成员名
选择对应布局时，`last` 始终指该侧最后一个有效 token。

共用 token 区间可放在记录顶层，成员对象中的同名区间优先；两侧不同区间放入各自对象。
区间使用各侧给定序列的物理坐标，并遵守普通命名区间规则；步骤显式引用的区间须在每侧存在。
所有要保留的顶层成员和区间都须包含在 `fields` 映射中；成员内部的字段不会被此映射拆开。

paired 记录不得再提供顶层 `input_ids`、`attention_mask` 或 `special_token_mask`，
以免把一个布局误用于两侧；此类混用和非法成员会在运行时预检报错，不再转成字符串继续运行。
本能力需要包含 paired 预分词支持的新版执行包；旧版 wheel 仍会把成员数组当文本处理。

### 额外资产

只有所选算子要求或需要复用外部结果时才准备。比如 MEMIT 的二阶矩可以直接引用
前序统计步骤，不必声明资产；冻结上下文模板或加载外部二阶矩时再声明。
模板最小文件内容为 `{"templates":["{input}"]}`：

```yaml
environment:
  assets:
    edit_contexts:
      kind: PromptTemplateSet
      source: ./assets/contexts.json
```

在 MEMIT 中使用 `contexts: [$env.assets.edit_contexts]`。省略 contexts 时只使用原始 prompt；
论文扩展上下文不能靠省略配置得到。外部统计使用 `kind: ActivationSecondMoment`，
并保持模型身份、层、组件和矩阵维度匹配，详见[二阶矩](operators/observation/compute_activation_second_moment_ZH.md)。
方向、scorer、协议清单等按消费算子说明准备；资产能否加载与能否作为某端口输入是不同要求。

运行输出 JSON 带有 `artifact_type`、`payload` 等封装。若算子支持加载同类型外部资产，
按其格式提取所需 `payload` 并保存，不能把整个输出封装直接当裸资产。
带张量 sidecar 的结果还需按对应格式保留引用的文件。
结果封装的读取方法见[结果与缓存](execution_ZH.md#结果与缓存)；
具体数值字段见生产该结果的算子页。`ResidualDirection` 的向量直接位于
`payload.values`（兼容字段为 `payload.direction`），是 JSON 数组，不需要另读张量文件。

### 固定版本、下载核验与离线资源

通用下载工具位于 `scripts/resources/`，从仓库根目录运行。目标路径由命令显式指定；YAML 本地路径仍相对于 YAML 文件目录。
下载不自动修改 YAML，使用者需将实际资源路径、固定 revision 与 checksum 写入配置。
运行下列示例前，将 `COMMIT_SHA` 替换为固定的 40 位 commit 哈希，
将 `SHA256_DIGEST` 替换为实际文件的 64 位十六进制 SHA-256 摘要。

```bash
python -m scripts.resources.download file https://example.org/data.jsonl my-study/data/data.jsonl --checksum SHA256_DIGEST
python -m scripts.resources.download file https://example.org/data.jsonl my-study/data/data.jsonl --checksum SHA256_DIGEST --offline-copy /path/to/verified.jsonl --offline
python -m scripts.resources.download model openai-community/gpt2 my-study/models/gpt2 --revision COMMIT_SHA
```

URL 下载必须校验 SHA-256 后才发布文件；已有目标内容不符时失败。模型默认只选择运行时文件，
包括分片权重索引；可重复传 `--allow` 显式选择。`--offline` 只使用本地资源，不把分支名作为固定版本。
各实验资源来源及输入字段见对应 README；完整实验需准备该方法要求的实际模型与数据。

模型在线下载先向 Hugging Face 获取固定 commit 的文件元数据，再逐文件核对大小与
Git blob/LFS 内容哈希。成功后在目标目录保存 `.mi-model-snapshot.json`，记录仓库、
commit、文件选择范围与各文件 SHA-256。网络错误不会把未经核验的旧目录标为成功。
`model --offline` 完全不访问 Hub，只接受此工具生成且身份一致的清单，并重新校验全部
已选文件；缺失、修改或额外文件均报错（Hub 的 `.cache` 元数据除外）。离线时应使用与
在线下载相同的 `--allow` 选择范围；默认范围核验默认选择的全部文件，显式范围的模型
可加载性由调用者负责。清单及文件应一起保存和搬运；清单用于完整性核验，不是签名。
已有无清单的目录需要先在线核验一次；混有其他文件的目录应改用独立下载目录。

ModelScope 镜像的来源版本、模型身份和历史逐文件 SHA-256 见
[固定镜像清单](modelscope_snapshots_ZH.md)。

### 实验专用数据准备

各方法专用的准备程序已放到对应的 `reproduce/<method>/prepare_data.py`，
与实验说明和配置一起维护。它们不随 Python 软件包单独分发；从仓库根目录运行，
例如 `python -m reproduce.h_neurons.prepare_data --help`。

命令参数中的相对路径以运行命令时所在的目录（这里要求为仓库根目录）为基准；
YAML 中的本地相对路径以 YAML 所在目录为基准。
两者对应同一文件的填写示例见[实验目录说明](../reproduce/README_ZH.md)。

| 方法 | 数据准备与使用说明 |
|---|---|
| CAST | [固定来源数据转换](../reproduce/conditional_activation_steering/README_ZH.md#数据准备) |
| H-Neurons | [小规模版本数据准备](../reproduce/h_neurons/README_ZH.md#数据准备) |
| Impact of Co-occurrence | [固定来源数据准备](../reproduce/impact_of_cooccurrence/README_ZH.md#数据准备) |
| Knowledge Circuits | [问题和答案序列转换](../reproduce/knowledge_circuits/README_ZH.md#数据准备) |
| sNeuron-TST | [按方法规则编码文本](../reproduce/sneuron_tst/README_ZH.md#数据准备) |
| Language-Specific Neurons | [按语言整理和编码文本](../reproduce/language_specific_neurons/README_ZH.md#数据准备) |

准备程序只生成输入材料，不运行实验或重写实验 YAML。生成后需将实际路径、
来源版本和新文件的 checksum 写入配置；各方法的数据规则以对应说明为准。
