from __future__ import annotations

import torch


def _known_capture(values: list[list[float]], *, layer: int = 0, record_id: str = "a"):
    tensor = torch.tensor(values, dtype=torch.float32)
    return [
        {
            "record_id": record_id,
            "layer": layer,
            "component": "layer.output",
            "positions": list(range(len(values))),
            "vectors": tensor,
            "groups": {"label": "positive"},
            "record": {"id": record_id, "input": "x", "_groups": {"label": "positive"}},
        }
    ]
