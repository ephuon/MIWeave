import pytest
import torch

from mi.operators.evaluation.score_attention_outliers.operator import score_attention_outliers
from tests.expansion_helpers import artifact
from tests.fixtures.attention_precision import attention_score_params, failed_fp16_attention_values


def _score(values, **metadata):
    maps = artifact(
        "AttentionMapSet",
        {
            "quantity": "probabilities",
            "head_reduction": "none",
            "rows": [{"record_id": "observed", "layer": 31, "values": values.tolist(), **metadata}],
        },
    )
    return score_attention_outliers(None, {"maps": maps}, attention_score_params(), "score")[
        "outliers"
    ]


def test_observed_l3_fp16_row_scores_without_renormalization():
    values = failed_fp16_attention_values()
    assert abs(float(values[0, 5].sum()) - 1) == pytest.approx(0.00033664703369140625)
    with pytest.raises(ValueError, match="sum to one"):
        _score(values)
    output = _score(values, source_dtype="float16")
    rows = output.payload["rows"]
    expected = values.mean(0).sum(0)
    assert len(rows) == 15
    for row in rows:
        assert row["score"] == float(expected[row["key_index"]])
        assert row["baseline"] == float(expected.mean())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_quantized_probability_rows_are_accepted_at_declared_precision(dtype):
    values = torch.tensor([[[1, 0, 0], [0.5, 0.5, 0], [1 / 3, 1 / 3, 1 / 3]]], dtype=dtype)
    output = _score(values, source_dtype=str(dtype).removeprefix("torch."))
    assert len(output.payload["rows"]) == 3


@pytest.mark.parametrize("metadata", [{}, {"source_dtype": "float32"}, {"source_dtype": "float64"}])
def test_legacy_and_full_precision_checks_stay_strict(metadata):
    with pytest.raises(ValueError, match="sum to one"):
        _score(failed_fp16_attention_values(), **metadata)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.25, 0.5, 1.25])
def test_invalid_probability_maps_fail_at_every_declared_precision(dtype, bad):
    values = torch.tensor([[[bad]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="finite|nonnegative|sum to one"):
        _score(values, source_dtype=dtype)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_falsely_declared_low_precision_is_rejected(dtype):
    values = torch.tensor([[[0.9998]]], dtype=torch.float64)
    with pytest.raises(ValueError, match="not representable"):
        _score(values, source_dtype=dtype)


@pytest.mark.parametrize("dtype", [None, "float8_e4m3fn", "torch.float16", {}, 16])
def test_invalid_precision_metadata_fails_closed(dtype):
    with pytest.raises(ValueError, match="unsupported.*source_dtype"):
        _score(torch.ones(1, 1, 1), source_dtype=dtype)
