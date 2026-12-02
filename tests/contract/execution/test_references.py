from types import SimpleNamespace

from mi.core.artifacts import (
    stable_digest,
)
from mi.core.execution.references import (
    _materialize_runtime_params,
)
from mi.core.schema import StepConfig
from mi.operators.builtin import install_builtin_implementations
from mi.operators.registry import build_default_registry


def test_train_probe_runtime_batch_size_is_materialized_into_cache_identity() -> None:
    registry = build_default_registry()
    install_builtin_implementations(registry)
    definition = registry.get("train_probe")
    assert definition is not None
    assert definition.implementation_version == "common-train-probe-prediction-domain-v5"
    context = SimpleNamespace(default_batch_size=4)
    inherited = StepConfig(
        id="probe",
        operator="train_probe",
        params={},
    )
    explicit = inherited.model_copy(update={"params": {"batch_size": 2}})

    inherited_params = _materialize_runtime_params(definition, inherited, context)
    explicit_params = _materialize_runtime_params(definition, explicit, context)

    assert inherited_params["batch_size"] == 4
    assert explicit_params["batch_size"] == 2
    assert stable_digest(inherited_params) != stable_digest(explicit_params)
