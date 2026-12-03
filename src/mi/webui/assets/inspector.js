/* Text interaction is local. Only the focused activation vector is requested. */
(() => {
    "use strict";
    let context = null, focus = 0, pinned = false, key = null;
    let sequence = 0, controller = null, timer = null;
    const heatmapGraphs = new WeakSet();
    const el = id => document.getElementById(id);
    const text = (id, value) => { el(id).textContent = value; };
    const number = value => Number(value).toPrecision(9);
    const attention = () => context && context.view === "attention";
    const cancel = () => {
        sequence += 1;
        if (controller) controller.abort();
        clearTimeout(timer);
    };
    function table(headers, rows) {
        const node = document.createElement("table");
        const head = document.createElement("thead"), body = document.createElement("tbody");
        const tr = document.createElement("tr");
        headers.forEach(value => {
            const th = document.createElement("th"); th.textContent = value; tr.append(th);
        });
        head.append(tr);
        rows.forEach(row => {
            const tr = document.createElement("tr");
            row.forEach(value => {
                const td = document.createElement("td"); td.textContent = value; tr.append(td);
            });
            body.append(tr);
        });
        node.append(head, body);
        el("value-list").replaceChildren(node);
    }
    function paint() {
        const weights = attention() ? context.weights[focus] : context.rms;
        const max = attention() ? 1 : weights.reduce((peak, v) => Number.isFinite(v) ? Math.max(peak, v) : peak, 1e-12);
        el("tokens").querySelectorAll(".token").forEach((node, i) => {
            const value = weights[i];
            const valid = Number.isFinite(value);
            const strength = valid ? Math.max(0, Math.min(1, value / max)) : 0;
            node.style.backgroundColor = valid ? `rgba(98,84,217,${0.035 + strength * 0.38})` : "transparent";
            node.classList.toggle("focused", i === focus);
            node.classList.toggle("pinned", pinned && i === focus);
            node.classList.toggle("invalid", !valid);
            node.setAttribute("aria-pressed", String(pinned && i === focus));
            node.title = `Position ${context.tokens[i].position} / ID ${context.tokens[i].id}\n` +
                (attention() ? (valid ? `Weight ${number(value)}` : "Invalid position for this query (masked)") : `Overall magnitude RMS ${number(value)}`);
        });
        text("focus-status", `${attention() ? "Query" : "Token"} ${context.tokens[focus].position} · ` +
            (pinned ? "Pinned" : "Hover"));
    }
    function info() {
        const token = context.tokens[focus];
        text("token-info", `${JSON.stringify(token.text)}\nPosition ${token.position} · Token ID ${token.id}\n` +
            `Layer ${context.layer}` + (attention() ? ` · Head ${context.head}` : ""));
    }
    function attentionDetail(updateList = true) {
        const row = context.weights[focus];
        const rows = row.map((weight, i) => ({weight, i})).filter(item => Number.isFinite(item.weight))
            .sort((a, b) => b.weight - a.weight || a.i - b.i);
        text("detail-title", "Attention weights");
        if (key !== null) {
            const target = context.tokens[key], weight = row[key];
            text("detail-note", `Key Position ${target.position} · ID ${target.id} · ${JSON.stringify(target.text)} · ` +
                (Number.isFinite(weight) ? `Weight ${number(weight)}` : "Invalid position (masked)"));
        } else {
            text("detail-note", `${rows.length} valid keys`);
        }
        text("values-label", `Keys · ${rows.length}`);
        if (updateList) table(["Position / ID", "Key Text", "Weight"], rows.map(({weight, i}) => [
            `${context.tokens[i].position} / ${context.tokens[i].id}`, JSON.stringify(context.tokens[i].text), number(weight)
        ]));
    }
    function vectorDetail() {
        cancel();
        const current = context, selected = focus, latest = sequence;
        text("detail-title", "Output vector");
        text("detail-note", "Loading…");
        text("values-label", "All dimensions");
        el("value-list").replaceChildren();
        // Hide a previous vector immediately so it cannot be mistaken for the new token.
        el("vector").style.visibility = "hidden";
        timer = setTimeout(async () => {
            controller = new AbortController();
            try {
                const response = await fetch("/_mi/vector", {
                    method: "POST", headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({revision: current.revision, view: current.view,
                        layer: current.layer, position: current.tokens[selected].position}),
                    signal: controller.signal,
                });
                const payload = await response.json();
                if (latest !== sequence || context !== current || focus !== selected) return;
                if (!response.ok) throw new Error(payload.error || "Read failed");
                const values = payload.values;
                text("detail-note", `${values.length} dimensions · RMS ${current.rms[selected].toPrecision(4)}`);
                text("values-label", `All ${values.length} dimensions`);
                table(["Dimension", "Activation"], values.map((value, i) => [i, String(value)]));
                window.dash_clientside.set_props("vector", {figure: {
                    data: [{type: "scatter", mode: "lines", x: values.map((_, i) => i), y: values,
                        line: {color: "#8171da", width: 1.3},
                        hovertemplate: "Dimension %{x}<br>Activation %{y:.8g}<extra></extra>"}],
                    layout: {template: "plotly_white", height: 240, autosize: true,
                        margin: {l: 48, r: 8, t: 15, b: 42}, showlegend: false,
                        font: {family: "Segoe UI, sans-serif", size: 10, color: "#9290a3"},
                        xaxis: {title: {text: "Dimension"}, rangemode: "tozero",
                            gridcolor: "#f3f2f8", zeroline: false},
                        yaxis: {title: {text: "Signed activation"}, gridcolor: "#f3f2f8",
                            zeroline: true, zerolinecolor: "#e0ddec"}}
                }});
                const reveal = () => {
                    if (latest !== sequence || context !== current) return;
                    const graph = el("vector").querySelector(".js-plotly-plot");
                    const shown = graph && graph.data && graph.data[0] && graph.data[0].y;
                    if (shown && shown.length === values.length &&
                        values.every((value, i) => value === shown[i])) {
                        el("vector").style.visibility = "visible";
                    } else requestAnimationFrame(reveal);
                };
                requestAnimationFrame(reveal);
            } catch (error) {
                if (error.name !== "AbortError" && latest === sequence) text("detail-note", `Read failed: ${error.message}`);
            }
        }, 35);
    }
    function renderHeatmap(data) {
        el("heatmap-panel").style.display = attention() ? "block" : "none";
        el("tokens").classList.toggle("attention-text", attention());
        if (!attention()) return;
        const identity = `${data.revision}/${data.layer}/${data.head}`;
        const positions = data.tokens.map(token => token.position);
        const range = [positions[0] - 0.5, positions[positions.length - 1] + 0.5];
        const escape = value => JSON.stringify(value).replace(/[&<>]/g,
            char => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"})[char]);
        const step = Math.max(1, Math.ceil(positions.length / 16));
        window.dash_clientside.set_props("attention-map", {figure: {
            data: [{type: "heatmap", x: positions, y: positions, z: data.weights,
                meta: identity, zmin: 0, zmax: 1, xgap: 1, ygap: 1,
                colorscale: [[0, "#ffffff"], [0.15, "#e4dff8"], [0.5, "#a493e9"], [1, "#6254d9"]],
                hoverongaps: false,
                customdata: data.weights.map((row, q) => row.map((_, k) =>
                    [escape(data.tokens[q].text), escape(data.tokens[k].text)])),
                hovertemplate: "Query %{y} · %{customdata[0]}<br>Key %{x} · %{customdata[1]}<br>Weight %{z:.6f}<extra></extra>",
                colorbar: {thickness: 8, len: 0.75, outlinewidth: 0,
                    tickvals: [0, 0.5, 1], tickfont: {size: 9}}}],
            layout: {template: "plotly_white", height: 380, autosize: true,
                margin: {l: 48, r: 35, t: 12, b: 45}, dragmode: false,
                font: {family: "Segoe UI, sans-serif", size: 10, color: "#9290a3"},
                plot_bgcolor: "#f3f2f8", hovermode: "closest",
                xaxis: {title: {text: "Key position"}, type: "linear", dtick: step,
                    range, constrain: "domain", fixedrange: true,
                    showgrid: false, zeroline: false},
                yaxis: {title: {text: "Query position"}, type: "linear", dtick: step,
                    range: [...range].reverse(), constrain: "domain",
                    fixedrange: true, showgrid: false,
                    zeroline: false, scaleanchor: "x", scaleratio: 1}}
        }});
        const bind = () => {
            if (context !== data || !attention()) return;
            const graph = el("attention-map").querySelector(".js-plotly-plot");
            if (!graph || !graph.on || graph.data?.[0]?.meta !== identity) {
                requestAnimationFrame(bind); return;
            }
            if (heatmapGraphs.has(graph)) return;
            heatmapGraphs.add(graph);
            const cell = event => {
                if (!attention() || graph.data?.[0]?.meta !==
                    `${context.revision}/${context.layer}/${context.head}`) return null;
                const point = event.points?.[0];
                if (!point || !Number.isFinite(point.z)) return null;
                const q = context.tokens.findIndex(token => token.position === point.y);
                const k = context.tokens.findIndex(token => token.position === point.x);
                return q >= 0 && k >= 0 ? {q, k} : null;
            };
            graph.on("plotly_hover", event => {
                const selected = cell(event);
                if (!selected || (pinned && focus !== selected.q)) return;
                if (!pinned) focus = selected.q;
                key = selected.k; show();
            });
            graph.on("plotly_click", event => {
                const selected = cell(event);
                if (!selected) return;
                pinned = true;
                focus = selected.q; key = selected.k; show();
            });
        };
        requestAnimationFrame(bind);
    }
    function show() {
        paint(); info();
        el("vector-panel").style.display = attention() ? "none" : "block";
        if (attention()) { cancel(); attentionDetail(); } else vectorDetail();
    }
    function hover(i) {
        if (pinned) {
            if (attention()) { key = i; attentionDetail(false); }
            return;
        }
        if (focus === i) return;
        focus = i; key = null; show();
    }
    function click(i) {
        pinned = !(pinned && focus === i);
        focus = i; key = null; show();
    }
    document.addEventListener("keydown", event => {
        if (event.key === "Escape" && context && pinned) {
            pinned = false; key = null; show();
        }
    });
    window.miInspector = {render(data) {
        cancel();
        const previous = context;
        context = data;
        if (!data) {
            focus = 0; pinned = false; key = null;
            el("tokens").replaceChildren(); el("value-list").replaceChildren();
            ["token-info", "detail-note", "focus-status"].forEach(id => text(id, ""));
            el("vector").style.visibility = "hidden";
            el("heatmap-panel").style.display = "none";
            return null;
        }
        if (!previous || previous.revision !== data.revision) {
            focus = data.tokens.length - 1; pinned = false; key = null;
        }
        if (!previous || previous.revision !== data.revision || previous.view !== data.view) {
            el("values-disclosure").open = attention();
        }
        focus = Math.min(focus, data.tokens.length - 1);
        const fragment = document.createDocumentFragment();
        data.tokens.forEach((token, i) => {
            fragment.append(document.createTextNode(token.before));
            const span = document.createElement("span");
            span.className = "token"; span.textContent = token.text || "∅";
            span.dataset.position = token.position; span.tabIndex = 0;
            span.setAttribute("role", "button");
            span.setAttribute("aria-label", `Token Position ${token.position}, ${JSON.stringify(token.text)}`);
            span.addEventListener("pointerenter", () => hover(i));
            span.addEventListener("focus", () => hover(i));
            span.addEventListener("click", () => click(i));
            span.addEventListener("keydown", event => {
                if (event.key === "Enter" || event.key === " ") { event.preventDefault(); click(i); }
            });
            fragment.append(span);
        });
        fragment.append(document.createTextNode(data.trailing));
        el("tokens").replaceChildren(fragment);
        text("mapping-note", [data.truncated ? "Truncated" : "",
            data.mappingNote.includes("unavailable") ? "Token fragments" : ""].filter(Boolean).join(" · "));
        el("mapping-note").title = data.mappingNote;
        text("legend", attention() ? "Weight · 0–1" : "RMS · relative");
        el("legend").title = attention() ? "Attention from the selected query to each key." :
            "Root mean square of the token vector, scaled within this layer.";
        renderHeatmap(data);
        show();
        return {revision: data.revision, view: data.view, layer: data.layer, head: data.head};
    }};
})();
