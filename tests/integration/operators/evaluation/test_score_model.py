from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mi.core.executor import execute
from mi.operators.evaluation.score_model.operator import (
    _sequence_nll,
)
from mi.runtime.loading import load_model_runtime
from tests.fixtures.common_operator_config import _config


def test_teacher_forced_score_matches_direct_transformers_forward(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll"], "return_token_scores": True},
        outputs=["$steps.method.scores", "$steps.method.token_scores"],
    )
    result = execute(config, config_path=tmp_path / "score.yaml")
    observed = result.outputs["$steps.method.scores"].payload["rows"][0]["mean_nll"]

    runtime = load_model_runtime(config.environment)
    ids = runtime.tokenizer.encode("abcdef", add_special_tokens=False)
    tensor = torch.tensor([ids], dtype=torch.long)
    with torch.inference_mode():
        logits = runtime.forward(tensor, attention_mask=torch.ones_like(tensor)).logits
    expected = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]),
        tensor[:, 1:].reshape(-1),
    )
    assert observed == pytest.approx(float(expected), abs=1e-6)


def test_teacher_forced_score_promotes_low_precision_logits_to_fp32(monkeypatch) -> None:
    class Runtime:
        device = torch.device("cpu")
        handle = SimpleNamespace(identity=SimpleNamespace(backend="transformers"))

        def forward(self, input_ids, **_kwargs):
            logits = torch.tensor(
                [
                    [
                        [0.125, -0.5, 1.25, 0.0],
                        [2.0, -1.0, 0.25, 0.5],
                        [-0.25, 0.75, 1.5, -2.0],
                    ]
                ],
                dtype=torch.float16,
            )
            return type("Output", (), {"logits": logits})()

    original = F.cross_entropy
    observed_dtypes = []

    def checked_cross_entropy(logits, targets, **kwargs):
        observed_dtypes.append(logits.dtype)
        return original(logits, targets, **kwargs)

    monkeypatch.setattr(
        "mi.operators.evaluation.score_model.operator.F.cross_entropy", checked_cross_entropy
    )
    mean_nll, token_losses = _sequence_nll(Runtime(), [0, 1, 2], [])

    assert observed_dtypes == [torch.float32]
    assert math.isfinite(mean_nll)
    assert len(token_losses) == 2


def test_score_outputs_are_finite(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll", "perplexity"]},
        outputs=["$steps.method.scores"],
    )
    result = execute(config, config_path=tmp_path / "finite.yaml")
    score = result.outputs["$steps.method.scores"].payload["rows"][0]
    assert math.isfinite(score["mean_nll"])
    assert math.isfinite(score["perplexity"])
