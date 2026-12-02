from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mi.operators import paper as paper_operators
from tests.fixtures.masked_layout import _assert_layout_calls as _assert_layout_calls
from tests.fixtures.masked_layout import _context as _context
from tests.fixtures.masked_layout import _dataset as _dataset
from tests.fixtures.masked_layout import _runtime as _runtime
from tests.fixtures.masked_layout import _SpecialTokenToyTokenizer as _SpecialTokenToyTokenizer
from tests.fixtures.masked_layout import _spy_forward as _spy_forward


@pytest.mark.integration
@pytest.mark.parametrize(
    ("operator", "step_id"),
    [
        (paper_operators.attribute_units, "attribute"),
        (paper_operators.attribute_select_units, "attribute_select"),
    ],
)
def test_knowledge_neuron_attribution_uses_materialized_layout_and_repeated_mask(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operator: Callable[..., dict[str, Any]],
    step_id: str,
) -> None:
    runtime = _runtime()
    data, ids, attention_mask = _dataset(runtime)
    context = _context(tmp_path, runtime, data)
    calls = _spy_forward(monkeypatch, runtime)
    params = {
        "component": "mlp.post_activation",
        "layers": [0],
        "method": "integrated_gradients",
        "objective": "target_probability",
        "baseline": "zero",
        "steps": 2,
        "integration_rule": "riemann_right",
        "integration_batch_size": 2,
    }
    if operator is paper_operators.attribute_select_units:
        params["threshold_ratio"] = 0.2

    outputs = operator(context, {"data": data}, params, step_id)

    _assert_layout_calls(calls, ids, attention_mask, [1, 2])
    if operator is paper_operators.attribute_units:
        assert outputs["scores"].payload["records"][0]["target_token_index"] == 2
