from mi.core.schema import EnvironmentConfig


def _environment(source: str, *, backend: str = "transformers") -> EnvironmentConfig:
    return EnvironmentConfig.model_validate(
        {
            "model": {
                "backend": backend,
                "source": source,
                "revision": "builtin-v1" if source.startswith("builtin://") else None,
            },
            "tokenizer": {"source": "inherit"},
            "data": {"unused": {"source": "./unused.jsonl", "loader": "jsonl"}},
            "runtime": {
                "device": "cpu",
                "dtype": "float32",
                "allow_network": False,
            },
        },
        strict=True,
    )


def _transformer_lens_environment() -> EnvironmentConfig:
    return EnvironmentConfig.model_validate(
        {
            "model": {
                "backend": "transformer_lens",
                "source": "builtin://tiny-tlens-gpt2",
                "revision": "builtin-v1",
            },
            "tokenizer": {"source": "inherit"},
            "data": {"unused": {"source": "./unused.jsonl", "loader": "jsonl"}},
            "runtime": {
                "device": "cpu",
                "dtype": "float32",
                "allow_network": False,
            },
        },
        strict=True,
    )
