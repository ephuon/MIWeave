from __future__ import annotations

import pytest
import torch

from tests.fixtures.masked_layout import _assert_layout_calls as _assert_layout_calls
from tests.fixtures.masked_layout import _context as _context
from tests.fixtures.masked_layout import _dataset as _dataset
from tests.fixtures.masked_layout import _runtime as _runtime
from tests.fixtures.masked_layout import _SpecialTokenToyTokenizer as _SpecialTokenToyTokenizer
from tests.fixtures.masked_layout import _spy_forward as _spy_forward

pytest.importorskip("transformers")


@pytest.mark.integration
def test_knowledge_neurons_model_uses_locked_layer_norm_epsilon() -> None:
    runtime = _runtime()

    assert runtime.model.config.layer_norm_eps == pytest.approx(1.0e-5)
    layer_norms = [
        module for module in runtime.model.modules() if hasattr(module, "variance_epsilon")
    ]
    assert layer_norms
    assert all(module.variance_epsilon == pytest.approx(1.0e-5) for module in layer_norms)
    assert not any(isinstance(module, torch.nn.LayerNorm) for module in runtime.model.modules())
