import torch

from mi.models.handle import ModelHandle
from mi.runtime.model_runtime import ModelRuntime, ToyAdapter
from mi.runtime.tokenizer import tokenizer_handle
from mi.runtime.toy import ToyLM, ToyTokenizer


def _toy_runtime() -> ModelRuntime:
    model = ToyLM()
    model.eval()
    handle = ModelHandle.from_model(
        model,
        source="toy",
        revision="builtin-v1",
        backend="toy",
    )
    tokenizer = tokenizer_handle(
        ToyTokenizer(),
        source="toy",
        revision="builtin-v1",
        backend="toy",
        padding_side="right",
        truncation_side="right",
    )
    return ModelRuntime(
        handle=handle,
        tokenizer=tokenizer,
        adapter=ToyAdapter(handle),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
