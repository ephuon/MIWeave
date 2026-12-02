from __future__ import annotations

from pathlib import Path

import pytest

from tests.expansion_helpers import (
    artifact,
    toy_context,
)
from tests.fixtures.transformers_context import _tiny_gpt2_context as _tiny_gpt2_context
from tests.fixtures.transformers_context import _tiny_llama_context as _tiny_llama_context
from tests.fixtures.transformers_context import _with_transformers_model as _with_transformers_model


@pytest.fixture
def context(tmp_path: Path):
    return toy_context(tmp_path)


def _direction(context, values=None):
    values = values or [1.0] * 16
    return artifact(
        "ResidualDirection",
        {
            "values": values,
            "direction": values,
            "source_component": "layer.output",
            "source_layer": 0,
            "layer": 0,
            "model_fingerprint": context.model.fingerprint,
            "tokenizer_fingerprint": context.tokenizer.fingerprint,
        },
    )
