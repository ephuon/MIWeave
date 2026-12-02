import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mi.core.artifacts import stable_digest
from mi.core.schema import AssetConfig
from mi.runtime.assets import load_asset


def test_typed_asset_fingerprint_includes_content(tmp_path: Path) -> None:
    path = tmp_path / "templates.json"
    path.write_text(json.dumps({"templates": ["Before {input} after"]}), encoding="utf-8")
    config = AssetConfig.model_validate(
        {"kind": "PromptTemplateSet", "source": str(path)}, strict=True
    )
    first = load_asset("contexts", config, str(path))
    path.write_text(json.dumps({"templates": ["Changed {input}"]}), encoding="utf-8")
    second = load_asset("contexts", config, str(path))
    assert first.fingerprint != second.fingerprint
    assert first.content_digest == stable_digest(first.payload)


def test_prompt_template_asset_rejects_ambiguous_placeholder(tmp_path: Path) -> None:
    path = tmp_path / "templates.json"
    path.write_text(json.dumps({"templates": ["missing placeholder"]}), encoding="utf-8")
    config = AssetConfig.model_validate(
        {"kind": "PromptTemplateSet", "source": str(path)}, strict=True
    )
    with pytest.raises(ValueError, match="exactly once"):
        load_asset("contexts", config, str(path))


def test_official_anonymous_context_placeholder_is_normalized(tmp_path: Path) -> None:
    path = tmp_path / "contexts.json"
    path.write_text(json.dumps({"templates": ["Before. {}"]}), encoding="utf-8")
    config = AssetConfig.model_validate({"kind": "template", "source": str(path)}, strict=True)
    asset = load_asset("contexts", config, str(path))
    assert asset.payload["templates"] == ["Before. {input}"]


def test_official_rome_second_moment_asset_uses_runningstats_semantics(
    tmp_path: Path,
) -> None:
    path = tmp_path / "transformer.h.17.mlp.c_proj_float32_mom2_100000.npz"
    np.savez(
        path,
        **{
            "mom2.constructor": np.array("util.runningstats.SecondMoment()"),
            "mom2.count": np.array(4, dtype=np.int64),
            "mom2.mom2": np.array([[8.0, 4.0], [4.0, 12.0]], dtype=np.float32),
            "sample_size": np.array(100000, dtype=np.int64),
        },
    )
    config = AssetConfig.model_validate(
        {
            "kind": "ActivationSecondMoment",
            "source": str(path),
            "revision": "fixed-model-revision",
        },
        strict=True,
    )
    asset = load_asset("moment", config, str(path))
    assert asset.payload["layer"] == 17
    assert asset.payload["component"] == "mlp.post_activation"
    assert asset.payload["record_count"] == 100000
    assert asset.payload["token_count"] == 4
    assert asset.payload["model_revision"] == "fixed-model-revision"
    assert torch.equal(asset.payload["matrix"], torch.tensor([[2.0, 1.0], [1.0, 3.0]]))


def test_residual_direction_asset_is_strict_and_fingerprint_checked(tmp_path: Path) -> None:
    identity = {
        "model_fingerprint": "model",
        "tokenizer_fingerprint": "tokenizer",
        "source_component": "layer.output",
        "source_layer": 1,
        "feature_dimension": 2,
        "values": [1.0, -1.0],
    }
    path = tmp_path / "direction.json"
    path.write_text(
        json.dumps({**identity, "direction_fingerprint": stable_digest(identity)}),
        encoding="utf-8",
    )
    config = AssetConfig.model_validate(
        {"kind": "ResidualDirection", "source": str(path)}, strict=True
    )
    assert load_asset("direction", config, str(path)).kind == "ResidualDirection"

    path.write_text(
        json.dumps({**identity, "direction_fingerprint": stable_digest(identity), "typo": 1}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unknown fields"):
        load_asset("direction", config, str(path))
