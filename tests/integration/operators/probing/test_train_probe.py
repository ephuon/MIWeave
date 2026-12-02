from pathlib import Path

import pytest

from mi.core.artifacts import Artifact
from mi.core.executor import build_context
from mi.operators.probing.train_probe.operator import train_probe
from tests.fixtures.common_operator_config import _config


def test_probe_rejects_inconsistent_task_token_semantics(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        operator="score_model",
        params={"metrics": ["mean_nll"]},
        outputs=["$steps.method.scores"],
    )
    context = build_context(config, tmp_path / "probe-semantics.yaml")
    rows = []
    for index, (label, token_id) in enumerate([("A", 3), ("A", 3), ("B", 4), ("B", 4)]):
        rows.append(
            {
                "record_id": str(index),
                "label": label,
                "component": "layer.output",
                "layer": 0,
                "token": 0,
                "token_slot": "last",
                "token_id": token_id,
                "token_text": str(token_id),
                "values": [float(index), 1.0],
                "vector": [float(index), 1.0],
                "group_values": {"task": "one"},
                "annotations": {},
            }
        )
    activations = Artifact(
        "ActivationSet",
        {
            "rows": rows,
            "group_dimensions": ["task"],
            "annotation_dimensions": [],
        },
    )
    with pytest.raises(ValueError, match="inconsistent token semantics"):
        train_probe(
            context,
            {"activations": activations},
            {
                "group_by": "task",
                "train_fraction": 0.5,
                "controls": ["zero_input"],
                "epochs": 1,
                "learning_rate": 0.01,
                "weight_decay": 0.0,
            },
            "probe",
        )
