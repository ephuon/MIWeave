from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mi.operators.evaluation.score_targets import operator as paper_operators
from tests.fixtures.masked_layout import (
    _assert_layout_calls,
    _context,
    _dataset,
    _runtime,
    _spy_forward,
)

pytest.importorskip("transformers")


@pytest.mark.integration
def test_score_targets_uses_materialized_layout_and_attention_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime = _runtime()
    data, ids, attention_mask = _dataset(runtime)
    context = _context(tmp_path, runtime, data)
    calls = _spy_forward(monkeypatch, runtime)

    outputs = paper_operators.score_targets(
        context,
        {"data": data},
        {"metrics": ["probability"]},
        "score",
    )

    _assert_layout_calls(calls, ids, attention_mask, [1])
    with torch.no_grad():
        logits = runtime.model(
            input_ids=torch.tensor([ids], dtype=torch.long),
            attention_mask=torch.tensor([attention_mask], dtype=torch.long),
        ).logits[0, 2]
    expected = float(logits.float().softmax(-1)[7])
    observed = outputs["scores"].payload["rows"][0]
    assert observed["target_token_id"] == 7
    assert observed["probability"] == pytest.approx(expected, abs=1e-8)
