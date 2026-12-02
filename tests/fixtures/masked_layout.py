from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch

from mi.core.artifacts import LocalArtifactStore
from mi.core.progress import ProgressReporter
from mi.core.schema import DatasetConfig, EnvironmentConfig, TokenizerConfig
from mi.runtime.context import ExecutionContext
from mi.runtime.datasets import materialize_dataset_layouts
from mi.runtime.loading import load_model_runtime
from mi.runtime.model_runtime import ModelRuntime
from mi.runtime.tokenizer import tokenizer_handle
from mi.runtime.toy import DatasetResource, ToyTokenizer

pytest.importorskip("transformers")


class _SpecialTokenToyTokenizer(ToyTokenizer):
    cls_token_id = 62
    sep_token_id = 63

    def __init__(self) -> None:
        super().__init__()
        self.special_tokens_map.update(
            {
                "cls_token": "<cls>",
                "sep_token": "<sep>",
            }
        )

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids = super().encode(text, add_special_tokens=False)
        if add_special_tokens:
            return [self.cls_token_id, *ids, self.sep_token_id]
        return ids


def _runtime() -> ModelRuntime:
    environment = EnvironmentConfig.model_validate(
        {
            "model": {
                "backend": "transformers",
                "source": "builtin://tiny-bert",
                "revision": "builtin-v1",
                "attention_implementation": "eager",
                "layer_norm_implementation": "legacy_tf",
                "config_overrides": {"layer_norm_eps": 1.0e-5},
            },
            "tokenizer": {"source": "inherit"},
            "data": {"unused": {"source": "./unused.jsonl", "loader": "jsonl"}},
            "runtime": {
                "device": "cpu",
                "dtype": "float32",
                "allow_network": False,
            },
        },
        strict=True,
    )
    runtime = load_model_runtime(environment)
    runtime.tokenizer = tokenizer_handle(
        _SpecialTokenToyTokenizer(),
        source="builtin://special-token-toy",
        revision="v1",
        backend="transformers",
        padding_side="right",
        truncation_side="right",
    )
    return runtime


def _dataset(runtime: ModelRuntime) -> tuple[DatasetResource, tuple[int, ...], tuple[int, ...]]:
    dataset_config = DatasetConfig.model_validate(
        {
            "source": "./unused.jsonl",
            "loader": "jsonl",
            "tokenization": {
                "special_tokens": "tokenizer_default",
                "padding": "max_length",
                "overflow": {"mode": "truncate"},
            },
        },
        strict=True,
    )
    tokenizer_config = TokenizerConfig.model_validate(
        {
            "source": "inherit",
            "max_length": 6,
            "padding_side": "right",
            "truncation_side": "right",
        },
        strict=True,
    )
    records = [{"id": "fact-1", "input": "<5><mask><6>", "target": "<7>"}]
    layouts = materialize_dataset_layouts(
        records,
        dataset_config=dataset_config,
        tokenizer_config=tokenizer_config,
        tokenizer=runtime.tokenizer,
    )
    layout = layouts["fact-1"][0]
    assert layout.input_ids == (62, 5, 1, 6, 63, 0)
    assert layout.attention_mask == (1, 1, 1, 1, 1, 0)
    return (
        DatasetResource("prompts", records, "data-v1", dataset_config, layouts),
        layout.input_ids,
        layout.attention_mask,
    )


def _context(tmp_path: Path, runtime: ModelRuntime, data: DatasetResource) -> ExecutionContext:
    return ExecutionContext(
        config_path=tmp_path / "config.yaml",
        model=runtime.handle,
        tokenizer=runtime.tokenizer,
        datasets={"prompts": data},
        assets={},
        seed=7,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "runs",
        artifact_store=LocalArtifactStore(tmp_path / "cache"),
        model_runtime=runtime,
        progress=ProgressReporter(enabled=False),
    )


def _spy_forward(
    monkeypatch: pytest.MonkeyPatch,
    runtime: ModelRuntime,
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    calls: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    original = runtime.forward

    def observed(
        input_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        calls.append(
            (
                input_ids.detach().cpu().clone(),
                None if attention_mask is None else attention_mask.detach().cpu().clone(),
            )
        )
        return original(input_ids, attention_mask=attention_mask, **kwargs)

    monkeypatch.setattr(runtime, "forward", observed)
    return calls


def _assert_layout_calls(
    calls: list[tuple[torch.Tensor, torch.Tensor | None]],
    ids: tuple[int, ...],
    attention_mask: tuple[int, ...],
    batch_sizes: list[int],
) -> None:
    assert [inputs.shape[0] for inputs, _ in calls] == batch_sizes
    for inputs, observed_mask in calls:
        batch_size = inputs.shape[0]
        expected_ids = torch.tensor([ids] * batch_size, dtype=torch.long)
        expected_mask = torch.tensor([attention_mask] * batch_size, dtype=torch.long)
        assert torch.equal(inputs, expected_ids)
        assert observed_mask is not None
        assert torch.equal(observed_mask, expected_mask)
