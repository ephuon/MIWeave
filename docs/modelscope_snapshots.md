# Pinned ModelScope Snapshots

[English](modelscope_snapshots.md) | [中文](modelscope_snapshots_ZH.md)

When preparing models from ModelScope mirrors, use the [file manifest](modelscope_snapshots.json)
to verify sources, required files, and all 36 per-file SHA-256 values for the four models below.
Choose a model, download its files, and use the example below to verify them against the manifest.

| Manifest key | ModelScope repository | Mirror source version | File count |
|---|---|---|---|
| `model.llama2_7b` | `shakechen/Llama-2-7b-hf` | `master` | 9 |
| `model.llama2_7b_chat` | `shakechen/Llama-2-7b-chat-hf` | `master` | 9 |
| `model.llama3_8b` | `LLM-Research/Meta-Llama-3-8B` | `master` | 10 |
| `model.gptj_6b` | `AI-ModelScope/gpt-j-6b` | `v1.0.1` | 8 |

`model_revision` is the model identity used in experiments; `source_revision` is the branch or tag
used for the original mirror download. They are not interchangeable; in particular, the 40-character model identity revision is not a ModelScope
repository commit. Neither `master` nor tags guarantee immutable content; `file_sha256` pins the content.
This manifest preserves verifiable historical sources without guaranteeing that mirrors still serve those bytes.

After downloading every listed file, run this verification from the repository root, substituting your model key and local directory:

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

If a file is missing or a hash differs, do not treat the directory as this pinned model or replace manifest hashes with new ones.
Use a separate model directory to avoid mixing weights or tokenizers from different versions. Once all checks pass, explicitly set the YAML
model `source` to that local directory, relative to the YAML file, retaining the corresponding model identity revision.
The Hugging Face download tool's `model` subcommand does not accept ModelScope repositories or this mirror manifest.
