from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from dash import Dash, Input, Output, State, ctx, dcc, html
from flask import jsonify, request

from mi.core.schema import ExperimentConfig
from mi.webui.inspection import COMPONENTS, Inspector
from mi.webui.plots import vector_figure

VIEWS: Any = [
    {"label": "Layer output", "value": "layer.output"},
    {"label": "Attention output", "value": "attention.output"},
    {"label": "MLP output", "value": "mlp.output"},
    {"label": "Attention weights", "value": "attention"},
]


def _field(label: str, child: Any, *, id: str | None = None) -> Any:
    props: dict[str, Any] = {"id": id} if id else {}
    title = f"{label} index (zero-based)" if label in {"Layer", "Head"} else ""
    return html.Div([html.Label(label, title=title), child], className="field", **props)


def _default_dataset(config: ExperimentConfig) -> str:
    # Manifest serialization sorts mapping keys; use experiment references to
    # choose the primary dataset instead of relying on their serialized order.
    prefix = "$env.data."
    for step in config.steps:
        for raw in step.inputs.values():
            for value in raw if isinstance(raw, list) else [raw]:
                if value.startswith(prefix):
                    name = value.removeprefix(prefix)
                    if name in config.environment.data:
                        return name
    return next(iter(config.environment.data))


def create_app(*, manifest: Path | None = None, device: str | None = None) -> Any:
    """Local single-user UI. Capture tensors stay in server memory."""
    inspector = Inspector(device=device)
    app: Any = Dash(
        __name__, title="MIWeave · Text inspector", update_title="Working…",
        assets_folder=str(Path(__file__).with_name("assets")),
    )
    app.inspector = inspector
    revision = ""
    selection: tuple[Any, ...] = (None, None, None)
    page = "select"
    token_attrs: dict[str, Any] = {
        "aria-label": "Interactive token text",
        "title": "Hover to inspect. Click to pin. Esc to release.",
    }
    value_attrs: dict[str, Any] = {"aria-label": "Complete value list"}
    decorative_attrs: dict[str, Any] = {"aria-hidden": "true"}
    app.layout = html.Div([
        html.Header([
            html.Div([
                html.Span([html.I(), html.I(), html.I()], className="brand-mark",
                          **decorative_attrs),
                html.Span("MIWeave", className="brand"),
                html.Span("Model inspector", className="app-title"),
            ], className="brand-group"),
            html.Div(id="experiment-info", className="experiment-info"),
            html.Details([
                html.Summary("Open experiment", className="open-experiment"),
                html.Div([
                    _field("Manifest", dcc.Input(
                        id="manifest", value=str(manifest) if manifest else "",
                        placeholder="Path to manifest.json", type="text", debounce=True,
                    )),
                    html.Button("Open", id="open-manifest", n_clicks=0),
                ], className="manifest-form"),
            ], id="manifest-picker", className="manifest-picker", open=manifest is None),
        ], className="app-header"),
        dcc.Interval(id="startup", interval=200, max_intervals=1),
        dcc.Store(id="view-data"), dcc.Store(id="rendered"),
        html.Div([
            html.Aside([
                html.Div([html.Span("Workspace", className="eyebrow"),
                          html.H1("Input")], className="sidebar-heading"),
                _field("Dataset", dcc.Dropdown(id="dataset", clearable=False)),
                _field("Sample", dcc.Dropdown(id="sample", clearable=False,
                                               optionHeight=64, maxHeight=320)),
                _field("Input member", dcc.Dropdown(id="member", clearable=False),
                       id="member-field"),
                html.Pre(id="preview", className="preview", children="No sample selected"),
                html.Div([
                    html.Button("Collect", id="run", n_clicks=0),
                    html.Button("Reset", id="clear", n_clicks=0, className="secondary"),
                ], className="actions"),
                html.Button("Resume inspection", id="resume", n_clicks=0,
                            className="secondary resume", style={"display": "none"}),
                dcc.Loading(html.Div(id="status", className="status", role="status"), type="dot"),
                html.Div([
                    _field("Layer", dcc.RadioItems(id="layer", options=[0], value=0,
                                                   className="number-grid",
                                                   labelStyle={"display": "flex"})),
                    _field("Head", dcc.RadioItems(id="head", options=[0], value=0,
                                                  className="number-grid",
                                                  labelStyle={"display": "flex"}), id="head-field"),
                ], id="observation-controls", className="observation-controls",
                   style={"display": "none"}),
            ], id="selection-page", className="sidebar"),
            html.Main([
                html.Div([
                    html.Div([html.Span(), html.Span(), html.Span(), html.Span()],
                             className="empty-glyph", **decorative_attrs),
                    html.H2("Ready to explore"),
                    html.P("Select a sample and collect its outputs."),
                ], id="empty-state", className="empty-state"),
                html.Div([
                    html.Div([
                        html.Div(id="result-summary", className="summary"),
                        html.Button("Change input", id="back", n_clicks=0, className="text-button"),
                    ], className="result-header"),
                    dcc.RadioItems(id="view", options=VIEWS, value=COMPONENTS[0],
                                   className="view-tabs"),
                    html.Div([
                        html.Section([
                            html.Div([
                                html.H2("Tokens"), html.Span(id="legend", className="legend"),
                            ], className="pane-heading"),
                            html.Div(id="tokens", className="token-text", role="group",
                                     **token_attrs),
                            html.Div([
                                html.Span(id="focus-status", className="focus-status",
                                          role="status"),
                                html.Span(id="mapping-note", className="mapping-note"),
                            ], className="token-footer"),
                            html.Div([
                                html.Div([
                                    html.H2("Attention heatmap"),
                                    html.Span("Query × Key", className="heatmap-caption"),
                                ], className="pane-heading"),
                                html.Div(dcc.Graph(
                                    id="attention-map",
                                    figure={"data": [], "layout": {"height": 380}},
                                    config={"displayModeBar": False, "responsive": True},
                                ), className="heatmap-chart"),
                            ], id="heatmap-panel", className="heatmap-panel",
                               style={"display": "none"}),
                        ], className="text-pane"),
                        html.Section([
                            html.Div([html.Span("Inspector", className="eyebrow"),
                                      html.H2(id="detail-title", children="Token details")],
                                     className="detail-heading"),
                            html.Pre(id="token-info", className="token-info"),
                            html.P(id="detail-note", className="detail-note", role="status"),
                            html.Div(dcc.Graph(id="vector", figure=vector_figure([]),
                                               config={"displayModeBar": False,
                                                       "responsive": True}), id="vector-panel"),
                            html.Details([
                                html.Summary("Values", id="values-label"),
                                html.Div(id="value-list", className="value-list", tabIndex=0,
                                         **value_attrs),
                            ], id="values-disclosure", className="values-disclosure"),
                        ], className="detail-pane"),
                    ], className="workspace"),
                    html.Details([
                        html.Summary("Run details"),
                        html.Pre(id="metadata"),
                        html.P(id="attention-note", className="muted"),
                    ], className="run-details"),
                ], id="inspection-page", style={"display": "none"}),
            ], className="main-panel"),
        ], className="app-body"),
    ], className="page")

    @app.server.post("/_mi/vector")
    def read_vector() -> Any:
        value = request.get_json(silent=True) or {}
        result = inspector.result
        if result is None or value.get("revision") != revision:
            return jsonify(error="The sample has changed. Focus a token again."), 409
        component, layer, position = (value.get(k) for k in ("view", "layer", "position"))
        if (
            component not in COMPONENTS or type(layer) is not int or type(position) is not int
            or position not in result.positions
            or not 0 <= layer < result.activations[component].shape[0]
        ):
            return jsonify(error="Invalid component, layer, or token position."), 400
        values = result.activations[component][layer, result.positions.index(position)].tolist()
        return jsonify(revision=revision, position=position, values=values)

    @app.callback(
        Output("dataset", "options"), Output("dataset", "value"),
        Output("sample", "options"), Output("sample", "value"),
        Output("member", "options"), Output("member", "value"), Output("member-field", "style"),
        Output("preview", "children"), Output("experiment-info", "children"),
        Output("status", "children"), Output("selection-page", "style"),
        Output("inspection-page", "style"), Output("resume", "style"),
        Output("layer", "options"), Output("layer", "value"),
        Output("head", "options"), Output("head", "value"), Output("head-field", "style"),
        Output("view", "options"), Output("view", "value"), Output("view-data", "data"),
        Output("result-summary", "children"), Output("metadata", "children"),
        Output("attention-note", "children"),
        Output("empty-state", "style"), Output("observation-controls", "style"),
        Output("status", "className"),
        Output("manifest-picker", "open"),
        Input("startup", "n_intervals"), Input("open-manifest", "n_clicks"),
        Input("dataset", "value"), Input("sample", "value"), Input("member", "value"),
        Input("run", "n_clicks"), Input("clear", "n_clicks"), Input("back", "n_clicks"),
        Input("resume", "n_clicks"), Input("view", "value"), Input("layer", "value"),
        Input("head", "value"), Input("manifest", "value"),
        State("status", "children"),
        running=[(Output(name, "disabled"), True, False) for name in (
            "open-manifest", "run", "dataset", "sample", "member", "clear", "back", "resume",
        )],
    )
    def update(
        startup: Any, _open: Any, dataset: str | None, sample: int | None,
        member: str | None, _run: Any, _clear: Any, _back: Any, _resume: Any,
        view: str, layer: int, head: int, path: str, status: str | None,
    ) -> tuple[Any, ...]:
        nonlocal revision, selection, page
        triggers = set(ctx.triggered_prop_ids.values())
        trigger = "open-manifest" if "open-manifest" in triggers else ctx.triggered_id
        status = status or ""
        try:
            if trigger == "open-manifest" or (trigger == "startup" and startup == 1 and path):
                if not path:
                    inspector.close()
                    raise ValueError("Enter a manifest path")
                opened = inspector.open(Path(path))
                dataset = _default_dataset(opened.config)
                inspector.select_dataset(dataset)
                sample, member = 0, None
                page = "select"
                status = "Ready to collect"
            elif trigger == "dataset" and dataset != selection[0] and dataset:
                inspector.select_dataset(dataset)
                sample, member = 0, None
            elif trigger == "sample" and sample != selection[1]:
                member = None
            elif trigger == "manifest":
                inspector.close()
                dataset, sample, member = None, None, None
                page = "select"
                status = ""
            elif trigger == "clear":
                inspector.clear()
                page = "select"
                status = "Ready to collect" if inspector.experiment else ""
            if type(sample) is int and 0 <= sample < len(inspector.records):
                selected_input = inspector.records[sample]["input"]
                if isinstance(selected_input, dict):
                    if member not in selected_input:
                        member = next(iter(selected_input))
                else:
                    member = None
            current = (dataset, sample, member)
            if current != selection:
                inspector.clear()
                page = "select"
                status = "Ready to collect"
            selection = current
            if "run" in triggers:
                if sample is None:
                    raise ValueError("Select a sample first")
                inspector.observe(sample, member)
                revision = uuid4().hex
                page = "inspect"
                status = "Collection complete"
            elif trigger == "back":
                page = "select"
            elif trigger == "resume" and inspector.result is not None:
                page = "inspect"
        except Exception as error:
            inspector.clear()
            page = "select"
            status = f"Unable to inspect: {error}"
            if inspector.experiment is None:
                dataset, sample, member = None, None, None
            selection = (dataset, sample, member)
        experiment, result = inspector.experiment, inspector.result
        datasets = list(experiment.config.environment.data) if experiment else []
        samples = []
        for i, record in enumerate(inspector.records):
            preview_text = " ".join(str(record["input"]).split())
            samples.append({
                "label": html.Div([
                    html.Span(str(record["id"]), className="sample-option-id"),
                    html.Span(preview_text, className="sample-option-preview"),
                ], className="sample-option"),
                "value": i,
                "search": f"{record['id']} {preview_text}",
                "title": f"{record['id']} · {preview_text}",
            })
        selected = inspector.records[sample] if (
            type(sample) is int and 0 <= sample < len(inspector.records)
        ) else None
        members = (
            list(selected["input"]) if selected and isinstance(selected["input"], dict) else []
        )
        preview = selected["input"] if selected else "No sample selected"
        if isinstance(preview, dict):
            preview = preview.get(member, "Select an input member")
        model_source = experiment.config.environment.model.source if experiment else ""
        info = (
            [html.Span(experiment.config.experiment.name, className="experiment-name"),
             html.Span(model_source.replace("\\", "/").rsplit("/", 1)[-1],
                       className="model-badge", title=model_source)]
            if experiment else []
        )
        data, metadata, note = None, "", ""
        summary: list[Any] = []
        layers, heads = [0], [0]
        options = [dict(item) for item in VIEWS]
        if result is not None:
            layers = list(range(result.activations[COMPONENTS[0]].shape[0]))
            layer = layer if layer in layers else 0
            if result.attention is not None:
                heads = list(range(result.attention.shape[1]))
            else:
                options[-1]["disabled"] = True
                if view == "attention":
                    view = COMPONENTS[0]
            head = head if head in heads else 0
            display = result.display
            tokens = [
                {"position": p, "id": result.layout.input_ids[p],
                 "text": display.pieces[i] if display else result.layout.tokens[p],
                 "before": display.before[i] if display else ""}
                for i, p in enumerate(result.positions)
            ]
            data = {
                "revision": revision, "view": view, "layer": layer, "head": head,
                "tokens": tokens, "trailing": display.trailing if display else "",
                "mappingNote": display.note if display else "Showing native token pieces.",
                "truncated": result.layout.truncated,
            }
            if view == "attention" and result.attention is not None:
                matrix = result.attention[layer, head]
                data["weights"] = [[float(v) if np.isfinite(v) else None for v in row]
                                   for row in matrix]
            else:
                data["rms"] = result.rms(view)[layer].tolist()
            summary = [
                html.Span(f"Sample {result.metadata['record_id']}", className="sample-name"),
                html.Span(f"{len(tokens)} tokens", className="token-count"),
                html.Span("Base model", className="badge"),
            ]
            if result.metadata["member"]:
                summary.append(html.Span(result.metadata["member"], className="badge"))
            if experiment and not experiment.config.environment.data[str(dataset)].checksum:
                summary.append(html.Span("Unverified data", className="badge warning",
                                         title=result.metadata["dataset_version"]))
            metadata = json.dumps(result.metadata, ensure_ascii=False, indent=2)
            note = result.attention_note
        else:
            revision = ""
            page = "select"
            layer, head = 0, 0
        return (
            datasets, dataset, samples, sample, members, member,
            {} if members else {"display": "none"}, str(preview), info, status,
            {},
            {} if page == "inspect" else {"display": "none"},
            {} if result and page == "select" else {"display": "none"}, layers, layer, heads, head,
            {} if view == "attention" else {"display": "none"}, options, view, data,
            summary, metadata, note,
            {"display": "none"} if page == "inspect" else {},
            {} if result and page == "inspect" else {"display": "none"},
            "status error" if status.startswith("Unable to inspect:") else "status",
            experiment is None,
        )

    app.clientside_callback(
        "function(data) { return window.miInspector.render(data); }",
        Output("rendered", "data"), Input("view-data", "data"),
    )
    return app


def launch(
    *, manifest: Path | None = None, host: str = "127.0.0.1", port: int = 7860,
    device: str | None = None,
) -> None:
    app = create_app(manifest=manifest, device=device)
    try:
        app.run(host=host, port=port, debug=False, use_reloader=False, threaded=False)
    finally:
        app.inspector.close()
