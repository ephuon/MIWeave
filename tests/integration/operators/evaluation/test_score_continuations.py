import math
from types import SimpleNamespace

import pytest
import torch

from mi.operators.evaluation.score_continuations.operator import score_continuations
from tests.expansion_helpers import dataset, toy_context


def test_continuation_uniform_logits_preserve_candidate_order_and_ties(tmp_path, monkeypatch):
    context = toy_context(tmp_path)
    data = dataset(
        context,
        [
            {
                "id": "a",
                "input": "ab",
                "candidates": {"first": "c", "second": "de"},
                "preferred_candidate": "second",
            }
        ],
    )

    def uniform(input_ids, **kwargs):
        return SimpleNamespace(logits=torch.zeros((*input_ids.shape, 64)))

    monkeypatch.setattr(context.model_runtime, "forward", uniform)
    row = score_continuations(context, {"data": data}, {}, "score")["evaluation"].payload["rows"][0]
    assert list(row["candidates"]) == ["first", "second"]
    assert [value["token_count"] for value in row["scores"]] == [1, 2]
    assert all(value["mean_nll"] == pytest.approx(math.log(64)) for value in row["scores"])
    assert all(
        value["geometric_mean_probability"] == pytest.approx(1 / 64) for value in row["scores"]
    )
    assert row["preferred_index"] == 1
    assert row["preferred_success"] is False
    assert row["probability_margin"] == 0.0


@pytest.mark.parametrize("prefix,candidate", [("", "a"), ("a", "")])
def test_continuation_rejects_empty_prefix_or_candidate(tmp_path, monkeypatch, prefix, candidate):
    context = toy_context(tmp_path)
    data = dataset(context, [{"id": "a", "input": prefix, "candidates": [candidate]}])
    original_encode = context.tokenizer.encode

    def encode(text, **kwargs):
        # ToyTokenizer normally supplies a fallback token for empty text. Exercise
        # the scorer's empty-token boundary explicitly with this tokenizer fixture.
        return [] if text == "" else original_encode(text, **kwargs)

    monkeypatch.setattr(context.tokenizer, "encode", encode)
    with pytest.raises(ValueError, match="non-empty prefix and candidate"):
        score_continuations(context, {"data": data}, {}, "score")
