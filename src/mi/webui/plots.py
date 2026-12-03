from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


def vector_figure(values: list[float], *, title: str = "Complete output vector") -> Any:
    figure = go.Figure(go.Scatter(
        x=list(range(len(values))), y=values, mode="lines", name=title,
        line={"color": "#8171da", "width": 1.3},
        hovertemplate="Dimension %{x}<br>Activation %{y:.8g}<extra></extra>",
    ))
    figure.update_layout(
        template="plotly_white", height=240,
        margin={"l": 48, "r": 8, "t": 15, "b": 42},
        font={"family": "Segoe UI, sans-serif", "size": 10, "color": "#9290a3"},
        xaxis={"title": "Dimension", "rangemode": "tozero", "gridcolor": "#f3f2f8",
               "zeroline": False},
        yaxis={"title": "Signed activation", "gridcolor": "#f3f2f8", "zeroline": True,
               "zerolinecolor": "#e0ddec"},
        showlegend=False,
    )
    return figure
