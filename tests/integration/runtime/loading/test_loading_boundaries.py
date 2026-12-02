import gc
import importlib
import json
import weakref
from types import SimpleNamespace

import pytest
import torch

from mi.runtime.loading import (
    environment_for_model,
    load_environment_model_runtimes,
    load_model_runtime,
    resolve_device,
    resolve_dtype,
)
from mi.runtime.loading.tiny import _builtin_model
from mi.runtime.loading.tokenizers import _load_tokenizer
from mi.runtime.loading.transformer_lens import (
    _load_transformer_lens_model,
    _read_transformer_lens_config,
)
from mi.runtime.loading.transformers import _load_transformers_model
from tests.fixtures.loading import _environment


def _owner(function):
    return importlib.import_module(function.__module__)


@pytest.mark.parametrize(
    "name,expected",
    [
        ("auto", torch.float32),
        ("float32", torch.float32),
        ("float16", torch.float16),
        ("bfloat16", torch.bfloat16),
    ],
)
def test_dtype_resolution_preserves_supported_values(name, expected):
    assert resolve_dtype(name) is expected


def test_unknown_dtype_is_rejected():
    with pytest.raises(KeyError):
        resolve_dtype("float64")


@pytest.mark.parametrize(
    "available,expected",
    [
        ((True, True, True, True), "cuda"),
        ((False, True, True, True), "xpu"),
        ((False, False, True, True), "npu"),
        ((False, False, False, True), "mps"),
        ((False, False, False, False), "cpu"),
    ],
)
def test_auto_device_priority(available, expected, monkeypatch):
    module = _owner(resolve_device)
    monkeypatch.delenv("MI_LOCAL_DEVICE", raising=False)
    monkeypatch.setattr(module.torch, "device", lambda value: value)
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: available[0])
    monkeypatch.setattr(module.torch, "xpu", SimpleNamespace(is_available=lambda: available[1]))
    monkeypatch.setattr(module, "is_torch_npu_available", lambda: available[2])
    monkeypatch.setattr(
        module.torch.backends, "mps", SimpleNamespace(is_available=lambda: available[3])
    )
    assert resolve_device("auto") == expected


@pytest.mark.parametrize(
    "requested,expected",
    [
        ("auto", "cuda:2"),
        ("cuda", "cuda:2"),
        ("cpu", "cpu"),
        ("cuda:1", "cuda:1"),
    ],
)
def test_local_parallel_device_only_overrides_auto_or_matching_unindexed_device(
    requested,
    expected,
    monkeypatch,
):
    module = _owner(resolve_device)
    monkeypatch.setenv("MI_LOCAL_DEVICE", "cuda:2")
    monkeypatch.setattr(module.torch, "device", lambda value: value)
    assert resolve_device(requested) == expected


def test_explicit_unavailable_npu_is_rejected(monkeypatch):
    monkeypatch.delenv("MI_LOCAL_DEVICE", raising=False)
    monkeypatch.setattr(_owner(resolve_device), "is_torch_npu_available", lambda: False)
    with pytest.raises(ValueError, match="Ascend NPU requires"):
        resolve_device("npu:0")


@pytest.mark.parametrize("source", ["builtin://tiny-gpt2", "builtin://unknown"])
def test_builtin_model_failure_restores_rng(source, monkeypatch):
    module = _owner(_builtin_model)

    def fail(*args, **kwargs):
        torch.rand(7)
        raise RuntimeError("construction failed")

    monkeypatch.setattr(module.transformers, "GPT2LMHeadModel", fail)
    state = torch.random.get_rng_state().clone()
    error = RuntimeError if source.endswith("gpt2") else ValueError
    with pytest.raises(error, match="construction failed|unknown builtin"):
        _builtin_model(source)
    assert torch.equal(torch.random.get_rng_state(), state)


def _config():
    return dict(
        schema_version="mi.transformer_lens_config/v1",
        n_layers=1,
        d_model=16,
        n_ctx=8,
        d_head=8,
        n_heads=2,
        d_mlp=32,
        d_vocab=17,
        act_fn="relu",
        normalization_type=None,
        seed=23,
    )


@pytest.mark.parametrize(
    "damage,pattern",
    [
        ("missing", "missing fields"),
        ("unknown", "unknown fields"),
        ("zero", "positive integer"),
        ("float", "positive integer"),
        ("seed", "seed must"),
    ],
)
def test_fixed_transformer_lens_config_rejects_invalid_fields(tmp_path, damage, pattern):
    payload = _config()
    if damage == "missing":
        del payload["n_ctx"]
    elif damage == "unknown":
        payload["guess"] = True
    elif damage in {"zero", "float"}:
        payload["n_layers"] = 0 if damage == "zero" else 1.5
    else:
        payload["seed"] = "23"
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=pattern):
        _read_transformer_lens_config(str(path))


@pytest.mark.parametrize("local", [False, True])
def test_transformer_lens_constructor_failure_restores_rng(tmp_path, monkeypatch, local):
    import transformer_lens

    source = "builtin://tiny-tlens-gpt2"
    if local:
        path = tmp_path / "config.json"
        path.write_text(json.dumps(_config()), encoding="utf-8")
        source = str(path)

    def fail(*args, **kwargs):
        torch.rand(9)
        raise RuntimeError("construction failed")

    monkeypatch.setattr(transformer_lens, "HookedTransformer", fail)
    state = torch.random.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="construction failed"):
        _load_transformer_lens_model(_environment(source, backend="transformer_lens"))
    assert torch.equal(torch.random.get_rng_state(), state)


@pytest.mark.parametrize(
    "family,kind", [("bert", "masked"), ("llama", "causal"), ("unknown", None)]
)
def test_transformers_dispatch_preserves_explicit_loading_options(monkeypatch, family, kind):
    module = _owner(_load_transformers_model)
    env = _environment("fixed/model")
    env.model.revision = "pinned"
    env.model.trust_remote_code = True
    env.model.attention_implementation = "eager"
    env.model.config_overrides = {"use_cache": False}
    env.runtime.dtype = "float16"
    config = SimpleNamespace(model_type=family, use_cache=True)
    calls = []

    def auto_config(source, **kwargs):
        calls.append(("config", source, kwargs))
        return config

    def load(kind):
        def inner(source, **kwargs):
            calls.append((kind, source, kwargs))
            return SimpleNamespace(config=config)

        return inner

    monkeypatch.setattr(module.transformers.AutoConfig, "from_pretrained", auto_config)
    monkeypatch.setattr(module.transformers.AutoModelForMaskedLM, "from_pretrained", load("masked"))
    monkeypatch.setattr(module.transformers.AutoModelForCausalLM, "from_pretrained", load("causal"))
    if kind is None:
        with pytest.raises(ValueError, match="unsupported Transformers architecture"):
            _load_transformers_model(env)
        assert len(calls) == 1
    else:
        assert _load_transformers_model(env).config is config
        assert calls[1] == (kind, "fixed/model", {"config": config, **calls[0][2]})
    assert calls[0] == (
        "config",
        "fixed/model",
        dict(
            local_files_only=True,
            trust_remote_code=True,
            revision="pinned",
            torch_dtype=torch.float16,
            attn_implementation="eager",
        ),
    )
    assert config.use_cache is False


@pytest.mark.parametrize("inherit", [True, False])
def test_tokenizer_source_revision_and_sides_are_explicit(monkeypatch, inherit):
    module = _owner(_load_tokenizer)
    env = _environment("fixed/model")
    env.model.revision = "model-revision"
    env.model.trust_remote_code = True
    env.tokenizer.padding_side = "left"
    env.tokenizer.truncation_side = "left"
    if not inherit:
        env.tokenizer.source = "fixed/tokenizer"
        env.tokenizer.revision = "tokenizer-revision"
    tokenizer = SimpleNamespace(pad_token_id=None, eos_token_id=1, eos_token="end")
    calls = []

    def load(source, **kwargs):
        calls.append((source, kwargs))
        return tokenizer

    monkeypatch.setattr(module.transformers.AutoTokenizer, "from_pretrained", load)
    monkeypatch.setattr(module, "tokenizer_handle", lambda value, **kwargs: (value, kwargs))
    value, metadata = _load_tokenizer(env)
    expected_source = "fixed/model" if inherit else "fixed/tokenizer"
    revision = "model-revision" if inherit else "tokenizer-revision"
    assert calls == [
        (expected_source, dict(local_files_only=True, trust_remote_code=True, revision=revision))
    ]
    assert value is tokenizer
    assert tokenizer.pad_token == "end"
    assert tokenizer.padding_side == tokenizer.truncation_side == "left"
    assert metadata == dict(
        source=expected_source,
        revision=revision,
        backend="transformers",
        padding_side="left",
        truncation_side="left",
    )


@pytest.mark.parametrize("allowed", [False, True])
def test_remote_transformer_lens_requires_explicit_network_opt_in(monkeypatch, allowed):
    import transformer_lens

    env = _environment("fixed/model", backend="transformer_lens")
    env.runtime.allow_network = allowed
    calls = []
    model = object()

    def load(source, **kwargs):
        calls.append((source, kwargs))
        return model

    monkeypatch.setattr(transformer_lens.HookedTransformer, "from_pretrained", load)
    if allowed:
        assert _load_transformer_lens_model(env) is model
        assert calls == [("fixed/model", dict(device="cpu", dtype=torch.float32))]
    else:
        with pytest.raises(ValueError, match="require allow_network=true"):
            _load_transformer_lens_model(env)
        assert calls == []


@pytest.mark.parametrize(
    "backend,source",
    [
        ("transformers", "builtin://tiny-gpt2"),
        ("transformer_lens", "builtin://tiny-tlens-gpt2"),
    ],
)
def test_tokenizer_failure_releases_unpublished_model_and_preserves_rng(
    monkeypatch, backend, source
):
    module = _owner(load_model_runtime)
    name = (
        "_load_transformers_model" if backend == "transformers" else "_load_transformer_lens_model"
    )
    original = getattr(module, name)
    references = []

    def load(env):
        model = original(env)
        references.append(weakref.ref(model))
        return model

    def fail(env):
        raise RuntimeError("tokenizer failed")

    state = torch.random.get_rng_state().clone()
    with monkeypatch.context() as patch:
        patch.setattr(module, name, load)
        patch.setattr(module, "_load_tokenizer", fail)
        with pytest.raises(RuntimeError, match="tokenizer failed"):
            load_model_runtime(_environment(source, backend=backend))
    gc.collect()
    assert len(references) == 1 and references[0]() is None
    assert torch.equal(torch.random.get_rng_state(), state)
    runtime = load_model_runtime(_environment(source, backend=backend))
    assert not runtime.model.training
    assert runtime.tokenizer.fingerprint


@pytest.mark.parametrize("failure", ["none", "tokenizer", "load"])
def test_named_model_loading_order_shared_tokenizer_and_failure_lifetime(monkeypatch, failure):
    env = _environment("primary")
    env.models = {
        name: env.model.model_copy(update={"source": name}) for name in ["first", "second"]
    }
    before = env.model_dump()
    calls, references = [], []

    class Runtime:
        pass

    def load(bound):
        calls.append(bound.model.source)
        assert bound is env if len(calls) == 1 else bound.models == {}
        if failure == "load" and len(calls) == 3:
            raise RuntimeError("named failed")
        runtime = Runtime()
        runtime.tokenizer = SimpleNamespace(
            fingerprint="other" if failure == "tokenizer" and len(calls) == 3 else "shared"
        )
        references.append(weakref.ref(runtime))
        return runtime

    monkeypatch.setattr(_owner(load_environment_model_runtimes), "load_model_runtime", load)
    if failure == "none":
        primary, named = load_environment_model_runtimes(env)
        assert primary is references[0]()
        assert list(named) == ["first", "second"]
        assert list(named.values()) == [r() for r in references[1:]]
    else:
        with pytest.raises(
            (ValueError, RuntimeError), match="shared tokenizer fingerprint|named failed"
        ):
            load_environment_model_runtimes(env)
        gc.collect()
        assert all(r() is None for r in references)
    assert calls == ["primary", "first", "second"]
    assert env.model_dump() == before
    bound = environment_for_model(env, env.models["first"])
    assert bound.model is env.models["first"]
    assert bound.runtime is env.runtime and bound.tokenizer is env.tokenizer
    assert bound.models == {} and env.models
