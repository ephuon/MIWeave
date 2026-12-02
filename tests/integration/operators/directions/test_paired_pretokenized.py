from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from mi.core.errors import ValidationPhase
from mi.core.executor import execute
from mi.core.schema import ExperimentConfig
from mi.core.validation import validate_through
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


@pytest.fixture
def tiny_model(tmp_path):
    directory = tmp_path / "model"
    raw = Tokenizer(WordLevel(
        {"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3,
         **{f"w{i}": i for i in range(4, 32)}}, unk_token="<unk>",
    ))
    raw.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", bos_token="<bos>",
        eos_token="<eos>", unk_token="<unk>",
    )
    tokenizer.save_pretrained(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
            attn_implementation="eager",
        ))
    model.eval()
    model.save_pretrained(directory)
    return directory, tokenizer, model


def _experiment(tmp_path, directory, records):
    path = tmp_path / "pairs.json"
    path.write_text(json.dumps(records))
    return ExperimentConfig.model_validate({
        "schema_version": "mi.core/v1", "experiment": {"name": "paired-input-contract"},
        "environment": {
            "model": {"backend": "transformers", "source": str(directory),
                      "attention_implementation": "eager"},
            "data": {"pairs": {
                "source": str(path), "loader": "json",
                "fields": {"id": "id", "left_ids": "left", "right_ids": "right"},
                "pairing": {"mode": "paired", "fields": ["left_ids", "right_ids"]},
                "tokenization": {"special_tokens": "none"},
            }},
            "runtime": {"device": "cpu", "dtype": "float32", "seed": 7,
                        "cache_dir": str(tmp_path / "cache"),
                        "output_dir": str(tmp_path / "runs"), "allow_network": False},
        },
        "steps": [{"id": "direction", "operator": "build_contrastive_mean_direction",
                   "inputs": {"data": "$env.data.pairs"},
                   "params": {"positive_member": "left_ids", "negative_member": "right_ids",
                              "component": "layer.output", "layer": 0,
                              "tokens": {"mode": "last"}, "normalization": "none"}}],
        "outputs": ["$steps.direction.direction"],
    }, strict=True)


def _direct_last(model, ids, mask):
    captured = []

    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        last = max(i for i, attended in enumerate(mask) if attended)
        captured.append(hidden[0, last].detach().clone())

    handle = model.model.layers[0].register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(torch.tensor([ids]), attention_mask=torch.tensor([mask]), use_cache=False)
    finally:
        handle.remove()
    return captured[0]


@pytest.mark.parametrize("representation", ["arrays", "objects", "mixed", "text"])
def test_paired_direction_matches_independent_last_valid_token_forward(
    tmp_path: Path, tiny_model, representation,
):
    directory, tokenizer, model = tiny_model
    records, differences = [], []
    for index, (left, right) in enumerate([([1, 4, 7], [1, 5, 7]),
                                          ([1, 8, 7], [1, 9, 7])]):
        left_mask, right_mask = [1] * len(left), [1] * len(right)
        if representation == "objects":
            left, right = [0, *left], [*right, 0]
            left_mask, right_mask = [0, 1, 1, 1], [1, 1, 1, 0]
            a = {"input_ids": left, "attention_mask": left_mask}
            b = {"input_ids": right, "attention_mask": right_mask}
        else:
            a = tokenizer.decode(left) if representation in {"mixed", "text"} else left
            b = tokenizer.decode(right) if representation == "text" else right
        records.append({"id": f"pair-{index}", "left": a, "right": b})
        differences.append(_direct_last(model, left, left_mask)
                           - _direct_last(model, right, right_mask))
    expected = torch.stack(differences).mean(0)
    assert float(expected.norm()) > 1e-5
    config = _experiment(tmp_path, directory, records)
    result = execute(config, config_path=tmp_path / "experiment.json")
    observed = torch.tensor(result.outputs["$steps.direction.direction"].payload["values"])
    torch.testing.assert_close(observed, expected, atol=1e-7, rtol=1e-5)


def test_invalid_member_is_reported_in_runtime_preflight(tmp_path, tiny_model):
    directory, _, _ = tiny_model
    config = _experiment(tmp_path, directory, [
        {"id": "bad-pair", "left": [1, 4, 7],
         "right": {"input_ids": [1, 5, 7], "attention_mask": [1]}},
    ])
    registry = build_default_registry()
    install_builtin_implementations(registry)
    issues = validate_through(config, registry,
                              config_path=tmp_path / "experiment.json",
                              through=ValidationPhase.RUNTIME)
    assert any(
        issue.code == "MI-RUNTIME-004" and "right_ids" in issue.message
        and "length" in issue.message for issue in issues
    ), [(issue.code, issue.message) for issue in issues]
    assert not (tmp_path / "cache").exists()
    assert not (tmp_path / "runs").exists()


def test_previous_runtime_cache_is_not_reused_for_paired_ids(tmp_path, tiny_model, monkeypatch):
    from mi.core.execution import context

    directory, _, _ = tiny_model
    config = _experiment(tmp_path, directory, [
        {"id": "pair", "left": [1, 4, 7], "right": [1, 5, 7]},
    ])
    with monkeypatch.context() as patch:
        patch.setattr(context, "_RUNTIME_SEMANTICS_VERSION",
                      "runtime-reproducibility-v4-explicit-spans")
        previous = execute(config, config_path=tmp_path / "experiment.json")
    current = execute(config, config_path=tmp_path / "experiment.json")
    repeated = execute(config, config_path=tmp_path / "experiment.json")
    assert previous.cache_hits == current.cache_hits == 0
    assert repeated.cache_hits == 1
