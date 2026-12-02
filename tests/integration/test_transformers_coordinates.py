import pytest
import torch

from mi.models.adapters.transformers import TransformersAdapter
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
    ModelParameterComponent,
    ParameterCoordinate,
)

transformers = pytest.importorskip("transformers")


def _tiny_rope_model(family: str):
    common = {
        "vocab_size": 31,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
    }
    if family == "llama":
        return transformers.LlamaForCausalLM(transformers.LlamaConfig(**common))
    if family == "mistral":
        return transformers.MistralForCausalLM(
            transformers.MistralConfig(**common, sliding_window=32)
        )
    if family == "phi":
        return transformers.PhiForCausalLM(transformers.PhiConfig(**common))
    raise AssertionError(family)


@pytest.mark.integration
@pytest.mark.parametrize("family", ["llama", "mistral", "phi"])
def test_attention_logits_are_post_rope_pre_softmax_and_capture_cleans_up(family: str) -> None:
    from transformers.modeling_utils import AttentionInterface

    model = _tiny_rope_model(family).eval()
    adapter = TransformersAdapter(model)
    coordinate = ModelCoordinate(ModelComponent.ATTENTION_LOGITS, 0)
    original = model.config._attn_implementation
    registered = set(AttentionInterface().keys())
    input_ids = torch.tensor([[1, 2, 3]])

    model.set_attn_implementation("eager")
    with torch.no_grad():
        expected_probabilities = model(input_ids, output_attentions=True).attentions[0].float()
    model.set_attn_implementation(original)
    with torch.no_grad(), adapter.attention_capture_mode(coordinate) as captures:
        model(input_ids, output_attentions=False)
        assert isinstance(captures, dict) and set(captures) == {0}
        logits, valid = captures[0]
        masked = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        expected = torch.softmax(masked, dim=-1)
        assert torch.allclose(expected, expected_probabilities, atol=1e-6, rtol=1e-6)

    assert model.config._attn_implementation == original
    assert set(AttentionInterface().keys()) == registered


@pytest.mark.integration
def test_attention_logits_capture_restores_registry_after_exception() -> None:
    from transformers.modeling_utils import AttentionInterface

    model = _tiny_rope_model("llama").eval()
    adapter = TransformersAdapter(model)
    original = model.config._attn_implementation
    registered = set(AttentionInterface().keys())
    with pytest.raises(RuntimeError, match="injected"):
        with adapter.attention_capture_mode(
            ModelCoordinate(ModelComponent.ATTENTION_LOGITS, 0)
        ):
            raise RuntimeError("injected")
    assert model.config._attn_implementation == original
    assert set(AttentionInterface().keys()) == registered


@pytest.mark.integration
@pytest.mark.parametrize("family", ["gpt2", "gptj", "bert", "llama"])
def test_tiny_transformer_capture_is_identity(family: str) -> None:
    if family == "gpt2":
        config = transformers.GPT2Config(
            vocab_size=31, n_embd=16, n_layer=2, n_head=2, n_positions=16
        )
        model = transformers.GPT2LMHeadModel(config)
    elif family == "gptj":
        config = transformers.GPTJConfig(
            vocab_size=31,
            n_embd=16,
            n_layer=2,
            n_head=2,
            n_positions=16,
            rotary_dim=8,
        )
        model = transformers.GPTJForCausalLM(config)
    elif family == "bert":
        config = transformers.BertConfig(
            vocab_size=31,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
        )
        model = transformers.BertForMaskedLM(config)
    else:
        config = transformers.LlamaConfig(
            vocab_size=31,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        model = transformers.LlamaForCausalLM(config)
    model.eval()
    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        baseline = model(input_ids).logits
    adapter = TransformersAdapter(model)
    with adapter.capture(ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)) as captured:
        with torch.no_grad():
            observed = model(input_ids).logits
    assert len(captured) == 1
    assert torch.equal(baseline, observed)


@pytest.mark.integration
@pytest.mark.parametrize("family", ["gpt2", "gptj", "bert", "llama"])
def test_identity_replacement_is_exact_and_hook_is_removed(family: str) -> None:
    if family == "gpt2":
        model = transformers.GPT2LMHeadModel(
            transformers.GPT2Config(vocab_size=31, n_embd=16, n_layer=2, n_head=2, n_positions=16)
        )
    elif family == "gptj":
        model = transformers.GPTJForCausalLM(
            transformers.GPTJConfig(
                vocab_size=31,
                n_embd=16,
                n_layer=2,
                n_head=2,
                n_positions=16,
                rotary_dim=8,
            )
        )
    elif family == "bert":
        model = transformers.BertForMaskedLM(
            transformers.BertConfig(
                vocab_size=31,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                intermediate_size=32,
            )
        )
    else:
        model = transformers.LlamaForCausalLM(
            transformers.LlamaConfig(
                vocab_size=31,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
            )
        )
    model.eval()
    adapter = TransformersAdapter(model)
    coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)
    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        baseline = model(input_ids).logits
        with adapter.replace(coordinate, lambda value: value):
            identity = model(input_ids).logits
        observed = model(input_ids).logits
    assert torch.equal(baseline, identity)
    assert torch.equal(baseline, observed)


@pytest.mark.integration
def test_nonidentity_replacement_changes_logits_and_cleans_up_after_error() -> None:
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(vocab_size=31, n_embd=16, n_layer=2, n_head=2, n_positions=16)
    )
    model.eval()
    adapter = TransformersAdapter(model)
    coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)
    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        baseline = model(input_ids).logits
        with adapter.replace(coordinate, lambda value: torch.zeros_like(value)):
            changed = model(input_ids).logits
    assert not torch.equal(baseline, changed)

    def fail(_value: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("replacement failed")

    with pytest.raises(RuntimeError, match="replacement failed"):
        with adapter.replace(coordinate, fail):
            model(input_ids)
    with torch.no_grad():
        restored = model(input_ids).logits
    assert torch.equal(baseline, restored)


@pytest.mark.integration
def test_temporary_weight_patch_restores_after_error() -> None:
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(vocab_size=31, n_embd=16, n_layer=1, n_head=2, n_positions=16)
    )
    adapter = TransformersAdapter(model)
    name, parameter = next(iter(model.named_parameters()))
    baseline = parameter.detach().clone()
    with pytest.raises(RuntimeError, match="boom"):
        with adapter.patch_weights({name: torch.ones_like(parameter)}):
            assert not torch.equal(parameter, baseline)
            raise RuntimeError("boom")
    assert torch.equal(parameter, baseline)


@pytest.mark.integration
def test_gpt2_public_output_projection_hides_conv1d_orientation() -> None:
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(vocab_size=31, n_embd=16, n_layer=1, n_head=2, n_positions=16)
    )
    adapter = TransformersAdapter(model)
    coordinate = ParameterCoordinate(ModelParameterComponent.MLP_OUTPUT_PROJECTION, layer=0)
    _, stored = adapter.resolve_parameter(coordinate)
    public = adapter.public_weight(coordinate)
    assert public.shape == stored.T.shape
    assert torch.equal(
        adapter.public_delta_to_storage(coordinate, torch.ones_like(public)),
        torch.ones_like(stored),
    )
