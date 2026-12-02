from copy import deepcopy

import pytest
from pydantic import ValidationError

from mi.core.schema import ExperimentConfig


def minimal_config() -> dict:
    return {
        "schema_version": "mi.core/v1",
        "experiment": {"name": "minimal"},
        "environment": {
            "model": {"backend": "transformers", "source": "toy", "revision": "builtin-v1"},
            "tokenizer": {"source": "inherit"},
            "data": {
                "items": {
                    "source": "./data.jsonl",
                    "loader": "jsonl",
                    "fields": {"input": "text"},
                }
            },
            "runtime": {},
        },
        "steps": [
            {
                "id": "generate",
                "operator": "generate_text",
                "inputs": {"data": "$env.data.items"},
                "params": {"max_new_tokens": 1},
            }
        ],
        "outputs": ["$steps.generate.generations"],
    }


def test_strict_schema_accepts_minimal_document() -> None:
    config = ExperimentConfig.model_validate(minimal_config(), strict=True)
    assert config.schema_version == "mi.core/v1"
    assert config.environment.runtime.allow_network is False
    assert config.environment.model.trust_remote_code is False
    assert config.environment.model.attention_implementation is None
    assert config.environment.model.layer_norm_implementation == "native"
    assert config.environment.models == {}


def test_transformers_numeric_compatibility_fields_are_explicit() -> None:
    value = minimal_config()
    value["environment"]["model"].update(
        {
            "attention_implementation": "eager",
            "layer_norm_implementation": "legacy_tf",
        }
    )
    config = ExperimentConfig.model_validate(value, strict=True)
    assert config.environment.model.attention_implementation == "eager"
    assert config.environment.model.layer_norm_implementation == "legacy_tf"


def test_non_transformers_backend_rejects_numeric_compatibility_fields() -> None:
    value = minimal_config()
    value["environment"]["model"].update(
        {
            "backend": "toy",
            "attention_implementation": "eager",
        }
    )
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(value, strict=True)


def test_schema_accepts_named_model_resources() -> None:
    value = minimal_config()
    value["environment"]["models"] = {
        "guide": {
            "backend": "transformers",
            "source": "organization/guide",
            "revision": "fixed-commit",
        }
    }
    config = ExperimentConfig.model_validate(value, strict=True)
    assert config.environment.models["guide"].source == "organization/guide"


def test_unknown_field_is_rejected() -> None:
    value = deepcopy(minimal_config())
    value["environment"]["runtime"]["mystery"] = True
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(value, strict=True)


def test_duplicate_step_ids_are_rejected() -> None:
    value = deepcopy(minimal_config())
    value["steps"].append(deepcopy(value["steps"][0]))
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(value, strict=True)
