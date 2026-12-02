import json

import pytest
import torch
import transformers

from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.models.adapters.transformer_lens import TransformerLensAdapter
from mi.models.adapters.transformers import TransformersAdapter
from mi.models.coordinates import ModelComponent, ModelCoordinate
from mi.operators.circuits.acdc.operator import _tl_graph
from mi.runtime.loading import load_model_runtime
from tests.fixtures.loading import _transformer_lens_environment as _environment

pytest.importorskip("transformer_lens")


@pytest.mark.integration
def test_transformer_lens_generation_falls_back_to_full_sequence_without_cache(
    tmp_path,
) -> None:
    data_path = tmp_path / "prompts.jsonl"
    data_path.write_text(json.dumps({"id": "one", "input": "hello"}) + "\n", encoding="utf-8")
    config = ExperimentConfig.model_validate(
        {
            "schema_version": "mi.core/v1",
            "experiment": {"name": "tl-no-cache-generation"},
            "environment": {
                "model": {
                    "backend": "transformer_lens",
                    "source": "builtin://tiny-tlens-gpt2",
                    "revision": "builtin-v1",
                },
                "tokenizer": {"source": "inherit"},
                "data": {
                    "prompts": {
                        "source": str(data_path),
                        "loader": "jsonl",
                        "fields": {"id": "id", "input": "input"},
                    }
                },
                "runtime": {
                    "device": "cpu",
                    "dtype": "float32",
                    "allow_network": False,
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "runs"),
                },
            },
            "steps": [
                {
                    "id": "generate",
                    "operator": "generate_text",
                    "inputs": {"data": "$env.data.prompts"},
                    "params": {
                        "strategy": "greedy",
                        "max_new_tokens": 2,
                        "stop_on_eos": False,
                    },
                }
            ],
            "outputs": ["$steps.generate.generations"],
        },
        strict=True,
    )

    result = execute(config, config_path=tmp_path / "experiment.yaml")

    rows = result.outputs["$steps.generate.generations"].payload["rows"]
    assert len(rows) == 1
    assert len(rows[0]["generated_token_ids"]) == 2


@pytest.mark.integration
def test_transformer_lens_identity_replacement_cleans_up() -> None:
    runtime = load_model_runtime(_environment())
    coordinate = ModelCoordinate(ModelComponent.MLP_OUTPUT, 0)
    input_ids = torch.tensor([[2, 3, 4]])
    with torch.inference_mode():
        baseline = runtime.forward(input_ids).logits
    with runtime.replace(coordinate, lambda value: value):
        with torch.inference_mode():
            replaced = runtime.forward(input_ids).logits
    with torch.inference_mode():
        after = runtime.forward(input_ids).logits
    assert torch.equal(baseline, replaced)
    assert torch.equal(baseline, after)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("component", "hook_name"),
    [
        (ModelComponent.EMBEDDING_OUTPUT, "blocks.0.hook_resid_pre"),
        (ModelComponent.LAYER_INPUT, "blocks.0.hook_resid_pre"),
        (ModelComponent.ATTENTION_OUTPUT, "blocks.0.hook_attn_out"),
        (ModelComponent.MLP_POST_ACTIVATION, "blocks.0.mlp.hook_post"),
        (ModelComponent.MLP_OUTPUT, "blocks.0.hook_mlp_out"),
        (ModelComponent.LAYER_OUTPUT, "blocks.0.hook_resid_post"),
    ],
)
def test_public_coordinates_equal_native_transformer_lens_cache(
    component: ModelComponent, hook_name: str
) -> None:
    runtime = load_model_runtime(_environment())
    coordinate = ModelCoordinate(
        component, None if component is ModelComponent.EMBEDDING_OUTPUT else 0
    )
    input_ids = torch.tensor([[2, 3, 4]])
    with runtime.capture(coordinate) as captured:
        with torch.inference_mode():
            runtime.forward(input_ids)
    with torch.inference_mode():
        _, cache = runtime.model.run_with_cache(input_ids, names_filter=[hook_name])
    assert torch.equal(captured[0], cache[hook_name])


@pytest.mark.integration
def test_transformer_lens_replacement_hook_cleans_up_after_error() -> None:
    runtime = load_model_runtime(_environment())
    input_ids = torch.tensor([[2, 3, 4]])
    coordinate = ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)
    with torch.inference_mode():
        baseline = runtime.forward(input_ids).logits

    def fail(_value: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("hook failure")

    with pytest.raises(RuntimeError, match="hook failure"):
        with runtime.replace(coordinate, fail):
            runtime.forward(input_ids)
    with torch.inference_mode():
        after = runtime.forward(input_ids).logits
    assert torch.equal(baseline, after)


@pytest.mark.integration
def test_transformer_lens_graph_expands_ports_features_and_positions() -> None:
    runtime = load_model_runtime(_environment())
    nodes, edges = _tl_graph(
        runtime.model,
        {
            "graph": {
                "attention_inputs": "split_qkv",
                "position_embeddings": "include",
                "features": "individual",
                "positions": "all_valid",
            }
        },
        sequence_length=2,
    )
    assert edges
    assert {node["port"] for node in nodes if node["component"] == "attention"} >= {
        "q",
        "k",
        "v",
        "result",
    }
    assert {node["position"] for node in nodes if node["position"] is not None} == {
        0,
        1,
    }
    assert any(node["component"] == "position_embedding" for node in nodes)
    assert any(node["feature"] is not None for node in nodes)
    for node in nodes:
        coordinate = ModelCoordinate.from_value(node["coordinate"])
        assert coordinate.to_dict() == node["coordinate"]
        assert "hook" not in node


@pytest.mark.integration
def test_combined_attention_uses_shared_residual_coordinate() -> None:
    runtime = load_model_runtime(_environment())
    nodes, _ = _tl_graph(
        runtime.model,
        {
            "graph": {
                "attention_inputs": "combined",
                "position_embeddings": "omit",
                "features": "component",
                "positions": "shared",
            }
        },
        sequence_length=3,
    )
    attention_inputs = [
        node for node in nodes if node["component"] == "attention" and node["port"] == "combined"
    ]
    assert len(attention_inputs) == runtime.num_layers
    assert all(node["head"] is None for node in attention_inputs)
    assert all(
        ModelCoordinate.from_value(node["coordinate"]).component is ModelComponent.ATTENTION_INPUT
        for node in attention_inputs
    )


@pytest.mark.integration
def test_same_weight_gpt2_public_coordinates_match_across_backends() -> None:
    from transformer_lens import HookedTransformer, HookedTransformerConfig
    from transformer_lens.pretrained.weight_conversions import convert_gpt2_weights

    state = torch.random.get_rng_state()
    torch.manual_seed(71)
    try:
        hf = transformers.GPT2LMHeadModel(
            transformers.GPT2Config(
                vocab_size=64,
                n_embd=16,
                n_layer=2,
                n_head=2,
                n_inner=64,
                n_positions=64,
                n_ctx=64,
                activation_function="gelu_new",
                resid_pdrop=0.0,
                embd_pdrop=0.0,
                attn_pdrop=0.0,
                layer_norm_epsilon=1e-5,
            )
        ).eval()
        cfg = HookedTransformerConfig(
            n_layers=2,
            d_model=16,
            n_ctx=64,
            d_head=8,
            n_heads=2,
            d_mlp=64,
            d_vocab=64,
            act_fn="gelu_new",
            normalization_type="LN",
            eps=1e-5,
            use_attn_result=True,
            use_hook_mlp_in=True,
            device="cpu",
        )
        tl = HookedTransformer(cfg).eval()
        incompatible = tl.load_state_dict(convert_gpt2_weights(hf, cfg), strict=False)
        assert not incompatible.unexpected_keys
        assert set(incompatible.missing_keys) <= {
            "blocks.0.attn.mask",
            "blocks.0.attn.IGNORE",
            "blocks.1.attn.mask",
            "blocks.1.attn.IGNORE",
            "unembed.b_U",
        }
        with torch.no_grad():
            tl.unembed.b_U.zero_()
    finally:
        torch.random.set_rng_state(state)

    hf_adapter = TransformersAdapter(hf)
    tl_adapter = TransformerLensAdapter(tl)
    input_ids = torch.tensor([[2, 3, 4, 5]])
    coordinates = [
        ModelCoordinate(ModelComponent.EMBEDDING_OUTPUT),
        ModelCoordinate(ModelComponent.LAYER_INPUT, 0),
        ModelCoordinate(ModelComponent.ATTENTION_OUTPUT, 0),
        ModelCoordinate(ModelComponent.MLP_POST_ACTIVATION, 0),
        ModelCoordinate(ModelComponent.MLP_OUTPUT, 0),
        ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0),
    ]
    for coordinate in coordinates:
        with hf_adapter.capture(coordinate) as hf_values:
            with torch.inference_mode():
                hf(input_ids)
        with tl_adapter.capture(coordinate) as tl_values:
            with torch.inference_mode():
                tl(input_ids, return_type="logits")
        assert torch.allclose(hf_values[0], tl_values[0], atol=2e-5, rtol=2e-5)
