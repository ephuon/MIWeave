from types import SimpleNamespace

import pytest
import torch

from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.runtime.loading import inspect_model_environment, load_model_runtime
from mi.runtime.loading import transformer_lens as loading_module
from tests.fixtures.loading import _transformer_lens_environment as _environment

pytest.importorskip("transformer_lens")


@pytest.mark.integration
def test_builtin_transformer_lens_runtime_is_offline_and_deterministic() -> None:
    environment = _environment()
    first = load_model_runtime(environment)
    second = load_model_runtime(environment)
    assert inspect_model_environment(environment).family == "transformer_lens_gpt2"
    assert first.handle.fingerprint == second.handle.fingerprint
    coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)
    input_ids = torch.tensor([[2, 3, 4]])
    with first.capture(coordinate) as captured:
        with torch.inference_mode():
            output = first.forward(input_ids)
    assert output.logits.shape == (1, 3, 64)
    assert len(captured) == 1


@pytest.mark.integration
def test_local_gpt2_checkpoint_converts_to_transformer_lens_offline(tmp_path, monkeypatch) -> None:
    import transformer_lens

    environment = _environment()
    environment.model.source = str(tmp_path)
    environment.model.revision = "local-test-revision"
    hf_model = SimpleNamespace(
        config=SimpleNamespace(
            model_type="gpt2",
            n_layer=12,
            n_embd=768,
            to_dict=lambda: {"model_type": "gpt2"},
        )
    )
    tokenizer = object()
    converted = SimpleNamespace()
    observed = {}

    monkeypatch.setattr(loading_module, "_load_transformers_model", lambda _env: hf_model)
    monkeypatch.setattr(
        loading_module.transformers.AutoTokenizer,
        "from_pretrained",
        lambda source, **kwargs: observed.update(tokenizer_source=source, tokenizer_kwargs=kwargs)
        or tokenizer,
    )

    monkeypatch.setattr(
        transformer_lens.loading_from_pretrained,
        "get_pretrained_model_config",
        lambda model_name, **kwargs: observed.update(model_name=model_name, config_kwargs=kwargs)
        or "tl-config",
    )
    monkeypatch.setattr(
        transformer_lens.loading_from_pretrained,
        "get_pretrained_state_dict",
        lambda model_name, config, model, **kwargs: observed.update(
            state_model_name=model_name,
            state_config=config,
            state_model=model,
            state_kwargs=kwargs,
        )
        or {"weight": torch.tensor(1.0)},
    )

    def construct(config, **kwargs):
        observed.update(constructed_config=config, constructor_kwargs=kwargs)
        converted.load_and_process_state_dict = lambda state, **load_kwargs: observed.update(
            state=state, load_kwargs=load_kwargs
        )
        converted.move_model_modules_to_device = lambda: observed.update(moved=True)
        return converted

    monkeypatch.setattr(transformer_lens, "HookedTransformer", construct)

    result = loading_module._load_transformer_lens_model(environment)

    assert result is converted
    assert observed["model_name"] == str(tmp_path)
    assert observed["config_kwargs"]["local_files_only"] is True
    assert observed["config_kwargs"]["hf_cfg"] == {"model_type": "gpt2"}
    assert observed["state_model"] is hf_model
    assert observed["state_kwargs"]["local_files_only"] is True
    assert observed["tokenizer_source"] == str(tmp_path)
    assert observed["tokenizer_kwargs"]["local_files_only"] is True
    assert observed["constructor_kwargs"]["tokenizer"] is tokenizer
    assert observed["load_kwargs"]["fold_ln"] is True
    assert observed["moved"] is True
