from pathlib import Path

import pytest
import torch

from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.runtime.loading import inspect_model_environment, load_model_runtime
from tests.fixtures.loading import _environment

transformers = pytest.importorskip("transformers")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("source", "family"),
    [
        ("builtin://tiny-gpt2", "gpt2"),
        ("builtin://tiny-gptj", "gptj"),
        ("builtin://tiny-bert", "bert"),
        ("builtin://tiny-llama", "llama"),
        ("builtin://tiny-mistral", "mistral"),
        ("builtin://tiny-phi", "phi"),
        ("builtin://tiny-gemma", "gemma"),
        ("builtin://tiny-qwen2", "qwen2"),
    ],
)
def test_builtin_tiny_models_load_offline_and_are_deterministic(source: str, family: str) -> None:
    environment = _environment(source)
    first = load_model_runtime(environment)
    second = load_model_runtime(environment)
    assert inspect_model_environment(environment).family == family
    assert first.handle.fingerprint == second.handle.fingerprint
    assert first.tokenizer.fingerprint == second.tokenizer.fingerprint
    input_ids = torch.tensor([[2, 3, 4]])
    coordinate = ModelCoordinate(ModelComponent.MLP_NONLINEARITY_OUTPUT, 0)
    with first.capture(coordinate) as captured:
        with torch.no_grad():
            output = first.forward(input_ids)
    assert output.logits.shape == (1, 3, 64)
    assert len(captured) == 1


@pytest.mark.integration
def test_local_checkpoint_and_tokenizer_load_without_network(tmp_path: Path) -> None:
    source_runtime = load_model_runtime(_environment("builtin://tiny-gpt2"))
    source_runtime.model.save_pretrained(tmp_path)

    tokenizers = pytest.importorskip("tokenizers")
    tokenizer_object = tokenizers.Tokenizer(
        tokenizers.models.WordLevel(
            vocab={"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "hello": 3},
            unk_token="[UNK]",
        )
    )
    tokenizer_object.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_object,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    tokenizer.save_pretrained(tmp_path)

    environment = _environment(str(tmp_path))
    runtime = load_model_runtime(environment)
    assert runtime.handle.identity.source == str(tmp_path)
    assert runtime.tokenizer.encode("hello") == [3]
