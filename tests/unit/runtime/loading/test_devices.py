from mi.runtime.loading import devices as loading_module
from mi.runtime.loading import resolve_device


def test_auto_device_detects_ascend_npu(monkeypatch) -> None:
    monkeypatch.setattr(loading_module.torch.cuda, "is_available", lambda: False)
    if hasattr(loading_module.torch, "xpu"):
        monkeypatch.setattr(loading_module.torch.xpu, "is_available", lambda: False)
    monkeypatch.setattr(loading_module, "is_torch_npu_available", lambda: True)
    monkeypatch.setattr(loading_module.torch, "device", lambda value: value)
    assert resolve_device("auto") == "npu"
