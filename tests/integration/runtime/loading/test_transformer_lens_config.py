import json
from pathlib import Path

import pytest
import torch

from mi.runtime.loading import inspect_model_environment, load_model_runtime
from tests.fixtures.loading import _environment


@pytest.mark.integration
def test_local_transformer_lens_config_loads_offline_with_numeric_tokenizer(
    tmp_path: Path,
) -> None:
    source = tmp_path / "architecture.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": "mi.transformer_lens_config/v1",
                "n_layers": 1,
                "d_model": 16,
                "n_ctx": 8,
                "d_head": 8,
                "n_heads": 2,
                "d_mlp": 32,
                "d_vocab": 17,
                "act_fn": "relu",
                "normalization_type": None,
                "seed": 23,
            }
        ),
        encoding="utf-8",
    )
    environment = _environment(str(source), backend="transformer_lens")
    runtime = load_model_runtime(environment)

    with torch.no_grad():
        output = runtime.forward(torch.tensor([[1, 2, 3]]))

    assert output.logits.shape == (1, 3, 17)
    assert inspect_model_environment(environment).num_layers == 1
    assert runtime.tokenizer.encode("1 2 =") == [1, 2, 16]
    with pytest.raises(ValueError, match="non-integer"):
        runtime.tokenizer.encode("1 two =")


@pytest.mark.integration
def test_local_transformer_lens_config_rejects_unknown_fields(tmp_path: Path) -> None:
    source = tmp_path / "architecture.json"
    source.write_text(
        json.dumps(
            {
                "schema_version": "mi.transformer_lens_config/v1",
                "n_layers": 1,
                "d_model": 16,
                "n_ctx": 8,
                "d_head": 8,
                "n_heads": 2,
                "d_mlp": 32,
                "d_vocab": 17,
                "act_fn": "relu",
                "normalization_type": None,
                "seed": 23,
                "implicit_guess": True,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown fields"):
        inspect_model_environment(_environment(str(source), backend="transformer_lens"))
