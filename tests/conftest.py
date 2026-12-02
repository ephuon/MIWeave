from __future__ import annotations

import pytest
import torch

from tests.helpers.expansion_coverage import missing_expansion_guards


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--mi-devices",
        action="store",
        default=None,
        help="comma-separated devices for distributed hardware tests",
    )


@pytest.fixture
def mi_devices(request: pytest.FixtureRequest) -> list[str]:
    raw = request.config.getoption("--mi-devices")
    if raw is None:
        pytest.skip("distributed hardware tests require --mi-devices")
    devices = [value.strip() for value in str(raw).split(",") if value.strip()]
    if len(devices) < 2 or len(devices) != len(set(devices)):
        pytest.fail("--mi-devices must contain at least two unique devices")
    marker = request.node.get_closest_marker("distributed_cuda")
    expected = "cuda" if marker is not None else "npu"
    if any(not value.startswith(f"{expected}:") for value in devices):
        pytest.fail(f"this test requires only indexed {expected} devices")
    indices = [int(value.split(":", maxsplit=1)[1]) for value in devices]
    if expected == "cuda":
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    else:
        npu = getattr(torch, "npu", None)
        count = npu.device_count() if npu is not None and npu.is_available() else 0
    if any(index >= count for index in indices):
        pytest.fail(f"requested {expected} devices are unavailable (device_count={count})")
    return devices


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Make the expansion coverage contract inseparable from a full expansion run."""
    if items and not items[0].config.getoption("--mi-devices"):
        skip_hardware = pytest.mark.skip(reason="pass --mi-devices to enable hardware parity")
        for item in items:
            if item.get_closest_marker("distributed_cuda") or item.get_closest_marker(
                "distributed_npu"
            ):
                item.add_marker(skip_hardware)

    missing = missing_expansion_guards({item.name for item in items})
    if missing:
        raise pytest.UsageError(
            "full expansion test collection omitted coverage guards: " + ", ".join(sorted(missing))
        )
