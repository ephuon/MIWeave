from mi.core.artifacts import Artifact


def _activations() -> Artifact:
    rows = []
    for index, label in enumerate(["A", "A", "B", "B"]):
        rows.append(
            {
                "record_id": str(index),
                "label": label,
                "component": "layer.output",
                "layer": 0,
                "token": 0,
                "token_slot": "last",
                "token_id": 3,
                "token_text": "token",
                "values": [float(index), 1.0],
                "vector": [float(index), 1.0],
                "group_values": {"task": "one"},
                "annotations": {},
            }
        )
    return Artifact(
        "ActivationSet",
        {
            "rows": rows,
            "group_dimensions": ["task"],
            "annotation_dimensions": [],
        },
    )
