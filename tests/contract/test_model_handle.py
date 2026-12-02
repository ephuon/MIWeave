from pathlib import Path

import pytest
import torch

from mi.models.bundles import load_derived_model_bundle, save_derived_model_bundle
from mi.models.handle import ModelHandle, reversible_parameter_patch, state_dict_digest
from mi.runtime.toy import ToyLM


def test_reversible_patch_restores_on_failure() -> None:
    model = ToyLM()
    handle = ModelHandle.from_model(model, source="toy", revision="v1", backend="transformers")
    before = state_dict_digest(model)
    parameter_name, parameter = next(iter(model.named_parameters()))
    try:
        with reversible_parameter_patch(handle, {parameter_name: torch.ones_like(parameter)}):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert state_dict_digest(model) == before


def test_derived_handle_has_parent_and_does_not_mutate_base() -> None:
    base_model = ToyLM()
    base = ModelHandle.from_model(base_model, source="toy", revision="v1", backend="transformers")
    clone = ToyLM()
    clone.load_state_dict(base_model.state_dict())
    with torch.no_grad():
        next(clone.parameters()).add_(1)
    edited = base.clone_with_model(clone, "update")
    assert edited.parent_fingerprint == base.fingerprint
    assert edited.fingerprint != base.fingerprint
    assert state_dict_digest(base_model) == base.identity.weight_digest


def test_derived_model_bundle_round_trips_and_rejects_corruption(tmp_path: Path) -> None:
    base_model = ToyLM()
    base = ModelHandle.from_model(base_model, source="toy", revision="v1", backend="toy")
    clone = ToyLM()
    clone.load_state_dict(base_model.state_dict())
    with torch.no_grad():
        next(clone.parameters()).add_(0.25)
    derived = base.clone_with_model(clone, "bundle-update")
    path = save_derived_model_bundle(
        tmp_path,
        derived,
        kind="test_delta",
        provenance={"operator": "test"},
    )
    reloaded = load_derived_model_bundle(path, base)
    assert reloaded.fingerprint == derived.fingerprint
    assert state_dict_digest(reloaded.model) == state_dict_digest(derived.model)

    with (path / "state.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_derived_model_bundle(path, base)
