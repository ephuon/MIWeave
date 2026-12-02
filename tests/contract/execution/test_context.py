
import pytest

from mi.core.execution.context import (
    _configure_runtime_reproducibility,
    _runtime_cache_identity,
)
from mi.core.schema import ExperimentConfig
from tests.contract.test_schema import minimal_config


def test_runtime_reproducibility_is_enforced_and_part_of_cache_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ExperimentConfig.model_validate(minimal_config(), strict=True)
    runtime = config.environment.runtime
    calls = []

    class NPU:
        @staticmethod
        def manual_seed_all(seed: int) -> None:
            calls.append(("npu", seed))

    monkeypatch.setattr(
        "mi.core.execution.context.torch.manual_seed",
        lambda seed: calls.append(("torch", seed)),
    )
    monkeypatch.setattr(
        "mi.core.execution.context.torch.use_deterministic_algorithms",
        lambda enabled: calls.append(("deterministic", enabled)),
    )
    monkeypatch.setattr("mi.core.execution.context.torch.npu", NPU(), raising=False)

    _configure_runtime_reproducibility(runtime)

    assert calls == [
        ("torch", runtime.seed),
        ("npu", runtime.seed),
        ("deterministic", runtime.deterministic),
    ]
    baseline = _runtime_cache_identity(runtime)
    assert baseline["version"] == "runtime-reproducibility-v5-paired-pretokenized"
    changed_seed = runtime.model_copy(update={"seed": runtime.seed + 1})
    changed_mode = runtime.model_copy(update={"deterministic": not runtime.deterministic})
    assert _runtime_cache_identity(changed_seed) != baseline
    assert _runtime_cache_identity(changed_mode) != baseline
