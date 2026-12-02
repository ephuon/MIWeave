from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from mi.core.artifacts import Artifact
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


def select_sparse_probe_units(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    features = _payload(inputs["features"])["rows"]
    data = _data(inputs)
    by_id = {str(record["id"]): record for record in data.records}
    if len(by_id) != len(data.records):
        raise ValueError("sparse probe data contains duplicate record IDs")
    positive, negative = set(params["positive_values"]), set(params["negative_values"])
    by_layer: dict[int, list[tuple[str, list[float], int, Any]]] = defaultdict(list)
    for row in features:
        record_id = str(row["record_id"])
        if record_id not in by_id:
            raise ValueError("sparse probe feature record is absent from data")
        record = by_id[record_id]
        label = record.get(
            params["class_field"], record.get("_groups", {}).get(params["class_field"])
        )
        if label not in positive | negative:
            continue
        values = np.asarray(row["values"], dtype=np.float64)
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError("sparse probe feature vectors must be finite and one-dimensional")
        split = record.get(
            params["split_field"], record.get("_groups", {}).get(params["split_field"])
        )
        by_layer[int(row.get("layer", 0))].append(
            (record_id, values.tolist(), 1 if label in positive else 0, split)
        )
    if not by_layer:
        raise ValueError("sparse probe has no eligible feature rows")
    try:
        from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]
    except ImportError as error:
        raise RuntimeError("select_sparse_probe_units requires scikit-learn") from error
    predictions: list[dict[str, Any]] = []
    probe_layers: dict[str, Any] = {}
    selection_layers: dict[str, list[int]] = {}
    expected_width: int | None = None
    for layer, items in sorted(by_layer.items()):
        widths = {len(item[1]) for item in items}
        if len(widths) != 1:
            raise ValueError("sparse probe feature widths differ within a layer")
        width = next(iter(widths))
        if expected_width is None:
            expected_width = width
        elif width != expected_width:
            raise ValueError("sparse probe feature widths differ across layers")
        x = np.asarray([item[1] for item in items], dtype=np.float64)
        y = np.asarray([item[2] for item in items], dtype=np.int64)
        splits = [item[3] for item in items]
        train_mask = np.asarray([value in set(params["train_values"]) for value in splits])
        if not train_mask.any() or len(set(y[train_mask].tolist())) != 2:
            raise ValueError("sparse probe training split must contain both classes at every layer")
        estimator = LogisticRegression(
            penalty=params["penalty"],
            C=float(params["regularization_c"]),
            solver=params["solver"],
            max_iter=int(params["max_iterations"]),
            random_state=ctx.seed_for(f"{step_id}:{layer}"),
        )
        estimator.fit(x[train_mask], y[train_mask])
        probabilities = estimator.predict_proba(x)[:, 1]
        coefficient = estimator.coef_[0]
        indices = np.flatnonzero(
            coefficient > 0 if params["coefficient_rule"] == "positive" else coefficient != 0
        ).tolist()
        selection_layers[str(layer)] = indices
        probe_layers[str(layer)] = {
            "coefficients": coefficient.tolist(),
            "intercept": estimator.intercept_.tolist(),
        }
        predictions.extend(
            {
                "record_id": record_id,
                "layer": layer,
                "probability": float(probability),
                "label": int(probability >= 0.5),
                "split": split,
            }
            for (record_id, _values, _label, split), probability in zip(
                items, probabilities, strict=True
            )
        )
    probe = {"classes": [0, 1], "layers": probe_layers, "solver": params["solver"]}
    return {
        "probe": _artifact(
            "SparseUnitProbe", probe, step_id, "select_sparse_probe_units", data=data
        ),
        "predictions": _artifact(
            "ProbePredictions",
            {"rows": predictions},
            step_id,
            "select_sparse_probe_units",
            data=data,
        ),
        "selection": _artifact(
            "NeuronSelection",
            {
                "component": "mlp.post_activation",
                "layers": selection_layers,
            },
            step_id,
            "select_sparse_probe_units",
            data=data,
        ),
    }
