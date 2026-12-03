from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pytest

from mi.cli import build_parser, main


def test_webui_owned_copy_is_english() -> None:
    import re

    root = Path(__file__).resolve().parents[2] / "src/mi/webui"
    for path in root.rglob("*"):
        if path.suffix in {".py", ".js", ".css"}:
            assert not re.search(r"[\u3400-\u9fff]", path.read_text(encoding="utf-8")), path


@pytest.mark.parametrize("port", ["0", "65536"])
def test_invalid_port_is_rejected(port, capsys) -> None:
    pytest.importorskip("dash")
    assert main(["webui", "--port", port]) == 2
    assert "between 1 and 65535" in capsys.readouterr().out


def test_webui_cli_defaults_and_lazy_optional_dependency_error(monkeypatch, capsys) -> None:
    args = build_parser().parse_args(["webui", "--manifest", "/tmp/run/manifest.json"])
    assert args.manifest == Path("/tmp/run/manifest.json")
    assert args.host == "127.0.0.1" and args.port == 7860 and args.device is None
    original = builtins.__import__

    def without_ui(name, *args, **kwargs):
        if name == "mi.webui.app":
            raise ModuleNotFoundError("No module named 'dash'", name="dash")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_ui)
    assert main(["webui"]) == 2
    assert "miweave[webui]" in capsys.readouterr().out


def test_vector_plot_preserves_all_dimensions_and_signed_values() -> None:
    pytest.importorskip("plotly")
    from mi.webui.plots import vector_figure

    values = [(-1) ** i * i / 10 for i in range(256)]
    figure = vector_figure(values)
    assert list(figure.data[0].x) == list(range(256))
    assert list(figure.data[0].y) == values
    assert figure.data[0].type == "scatter"
    assert figure.layout.yaxis.zeroline


class CallbackClient:
    def __init__(self, app, manifest):
        self.client = app.server.test_client()
        self.key, self.callback = next(iter(app.callback_map.items()))
        self.values = {
            "startup.n_intervals": 1, "open-manifest.n_clicks": 0,
            "dataset.value": None, "sample.value": None, "member.value": None,
            "run.n_clicks": 0, "clear.n_clicks": 0, "back.n_clicks": 0, "resume.n_clicks": 0,
            "view.value": "layer.output", "layer.value": 0, "head.value": 0,
            "manifest.value": str(manifest), "status.children": "",
        }

    def update(self, changed, value=None):
        if value is not None:
            self.values[changed] = value
        response = self.client.post("/_dash-update-component", json={
            "output": self.key,
            "outputs": [{"id": out.component_id, "property": out.component_property}
                        for out in self.callback["output"]],
            "inputs": [{**item, "value": self.values[f"{item['id']}.{item['property']}"]}
                       for item in self.callback["inputs"]],
            "state": [{**item, "value": self.values[f"{item['id']}.{item['property']}"]}
                      for item in self.callback["state"]],
            "changedPropIds": changed if isinstance(changed, list) else [changed],
        })
        assert response.status_code == 200, response.data.decode()
        result = response.get_json()["response"]
        for component, properties in result.items():
            for prop, value in properties.items():
                if f"{component}.{prop}" in self.values:
                    self.values[f"{component}.{prop}"] = value
        return result


def test_default_dataset_follows_experiment_references_not_manifest_key_order(tmp_path):
    pytest.importorskip("dash")
    from mi.webui.app import create_app
    from tests.integration.test_webui_inspection import make_run

    manifest = make_run(tmp_path)
    value = json.loads(manifest.read_text(encoding="utf-8"))
    datasets = value["resolved_config"]["environment"]["data"]
    datasets["aaa_unused"] = dict(datasets["prompts"])
    manifest.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    app = create_app(manifest=manifest)
    client = CallbackClient(app, manifest)
    opened = client.update("startup.n_intervals")
    assert opened["dataset"]["options"] == ["aaa_unused", "prompts"]
    assert opened["dataset"]["value"] == "prompts"
    app.inspector.close()


def test_pages_vectors_and_attention_match_capture_without_rerunning(tmp_path, monkeypatch) -> None:
    pytest.importorskip("dash")
    from mi.webui.app import create_app
    from tests.integration.test_webui_inspection import make_run

    manifest = make_run(tmp_path, padding=True)
    app = create_app(manifest=manifest)
    client = CallbackClient(app, manifest)
    assert client.client.get("/").status_code == 200
    assert client.client.get("/_dash-layout").status_code == 200
    assert client.client.get("/assets/inspector.js").status_code == 200
    opened = client.update("startup.n_intervals")
    assert opened["sample"]["value"] == 0 and len(opened["sample"]["options"]) == 2
    assert opened["member-field"]["style"] == {"display": "none"}
    captured = client.update("run.n_clicks", 1)
    assert "Collection complete" in captured["status"]["children"]
    assert captured["selection-page"]["style"] == {}
    assert captured["observation-controls"]["style"] == {}
    assert captured["empty-state"]["style"] == {"display": "none"}
    assert captured["inspection-page"]["style"] == {}
    data = captured["view-data"]["data"]
    result = app.inspector.result
    assert "".join(t["before"] + t["text"] for t in data["tokens"]) == "ab ab"
    assert len(data["tokens"]) == 5 < len(result.layout.input_ids)

    def unexpected_forward(*_args, **_kwargs):
        pytest.fail("view changes must not execute the model")

    monkeypatch.setattr(app.inspector.runtime, "forward", unexpected_forward)
    for component in ("layer.output", "attention.output", "mlp.output"):
        client.update("view.value", component)
        for layer in (0, 1):
            changed = client.update("layer.value", layer)["view-data"]["data"]
            assert "activations" not in changed and "weights" not in changed
            np.testing.assert_allclose(changed["rms"], result.rms(component)[layer])
            for i, position in enumerate(result.positions):
                vector = client.client.post("/_mi/vector", json={
                    "revision": data["revision"], "view": component,
                    "layer": layer, "position": position,
                })
                assert vector.status_code == 200
                np.testing.assert_array_equal(
                    vector.json["values"], result.activations[component][layer, i],
                )
    client.update("view.value", "attention")
    changed = client.update("head.value", 1)["view-data"]["data"]
    assert "rms" not in changed
    np.testing.assert_allclose(
        np.asarray(changed["weights"], dtype=float), result.attention[1, 1], equal_nan=True,
    )
    assert changed["weights"][0][1] is None
    back = client.update("back.n_clicks", 1)
    assert back["inspection-page"]["style"] == {"display": "none"}
    assert app.inspector.result is result
    assert client.update("resume.n_clicks", 1)["inspection-page"]["style"] == {}
    assert client.client.post("/_mi/vector", json={
        "revision": data["revision"], "view": "mlp.output", "layer": 0, "position": 11,
    }).status_code == 400  # padding is never a valid focus
    cleared = client.update("sample.value", 1)
    assert app.inspector.result is None
    assert cleared["view-data"]["data"] is None and cleared["metadata"]["children"] == ""
    assert cleared["empty-state"]["style"] == {}
    assert cleared["observation-controls"]["style"] == {"display": "none"}
    assert cleared["selection-page"]["style"] == {}
    assert client.client.post("/_mi/vector", json={"revision": data["revision"]}).status_code == 409
    app.inspector.close()


def test_failure_stays_on_selection_and_pair_selection_invalidates_result(tmp_path, monkeypatch):
    pytest.importorskip("dash")
    from mi.webui.app import create_app
    from tests.integration.test_webui_inspection import make_run

    manifest = make_run(tmp_path, paired=True)
    app = create_app(manifest=manifest)
    client = CallbackClient(app, manifest)
    opened = client.update("startup.n_intervals")
    assert opened["member-field"]["style"] == {}
    captured = client.update("run.n_clicks", 1)
    assert captured["view-data"]["data"]
    cleared = client.update("member.value", "right")
    assert cleared["view-data"]["data"] is None
    assert app.inspector.result is None

    def fail(*args):
        raise ValueError("injected failure")

    monkeypatch.setattr(app.inspector, "observe", fail)
    failed = client.update("run.n_clicks", 2)
    assert "injected failure" in failed["status"]["children"]
    assert failed["selection-page"]["style"] == {}
    assert failed["inspection-page"]["style"] == {"display": "none"}
    assert failed["view-data"]["data"] is None
    client.update("manifest.value", str(tmp_path / "other.json"))
    assert app.inspector.experiment is None
    app.inspector.close()


def test_edit_path_and_open_in_one_event_preserves_error(tmp_path):
    pytest.importorskip("dash")
    from mi.webui.app import create_app
    from tests.integration.test_webui_inspection import make_run

    manifest = make_run(tmp_path)
    app = create_app(manifest=manifest)
    client = CallbackClient(app, manifest)
    client.update("startup.n_intervals")
    client.values["manifest.value"] = str(tmp_path / "missing.json")
    client.values["open-manifest.n_clicks"] = 1
    failed = client.update(["manifest.value", "open-manifest.n_clicks"])
    assert "Unable to inspect" in failed["status"]["children"]
    assert failed["sample"]["value"] is None
    assert failed["dataset"]["value"] is None
    assert app.inspector.experiment is None
    cascaded = client.update("sample.value")
    assert "Unable to inspect" in cascaded["status"]["children"]
    app.inspector.close()
