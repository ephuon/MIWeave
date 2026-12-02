from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from typing import Any

import numpy as np
import torch

from mi.core.artifacts import Artifact, stable_digest
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared import capture as shared_capture
from mi.operators.shared import runtime as shared_runtime
from mi.operators.shared.artifacts import _expansion_artifact as _artifact
from mi.operators.shared.inputs import _data, _payload
from mi.runtime.context import ExecutionContext


@contextmanager
def _eap_model_scope(runtime: Any):
    if runtime.handle.identity.backend != "transformer_lens":
        yield
        return
    model = runtime.model
    use_attn_result = bool(model.cfg.use_attn_result)
    use_split_qkv_input = bool(model.cfg.use_split_qkv_input)
    use_hook_mlp_in = bool(model.cfg.use_hook_mlp_in)
    model.set_use_attn_result(True)
    model.set_use_split_qkv_input(True)
    model.set_use_hook_mlp_in(True)
    try:
        yield
    finally:
        model.set_use_attn_result(use_attn_result)
        model.set_use_split_qkv_input(use_split_qkv_input)
        model.set_use_hook_mlp_in(use_hook_mlp_in)


def _eap_discover_circuit_impl(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _data(inputs), shared_runtime._runtime(ctx, inputs)
    if runtime.handle.identity.backend not in {"toy", "transformer_lens"}:
        raise ValueError("EAP v1 supports only toy and TransformerLens graph adapters")
    if params["clean_member"] == params["corrupted_member"]:
        raise ValueError("EAP clean and corrupted members must differ")
    scorer = _payload(inputs["scorer"])
    if scorer.get("model_fingerprint") not in {None, runtime.handle.fingerprint}:
        raise ValueError("EAP scorer model fingerprint does not match")
    if scorer.get("tokenizer_fingerprint") not in {None, ctx.tokenizer.fingerprint}:
        raise ValueError("EAP scorer tokenizer fingerprint does not match")

    def coordinate(value: Any) -> ModelCoordinate:
        if not isinstance(value, dict):
            raise ValueError("EAP graph coordinates must be objects")
        result = ModelCoordinate.from_value(value)
        if result.layer is not None and result.layer >= runtime.num_layers:
            raise ValueError("EAP graph layer is out of range")
        return result

    graph = params["graph"]
    edge_specs = graph.get("edges") if isinstance(graph, dict) else None
    candidate_nodes: list[dict[str, Any]] = []
    candidate_edge_rows: list[dict[str, Any]] = []
    if (
        edge_specs is None
        and runtime.handle.identity.backend == "transformer_lens"
        and isinstance(graph, dict)
        and {"attention_inputs", "position_embeddings", "features", "positions"} & set(graph)
    ):
        if graph.get("attention_inputs", "split_qkv") != "split_qkv":
            raise ValueError("official EAP component graph requires split_qkv attention inputs")
        if graph.get("features", "component") != "component":
            raise ValueError("official EAP component graph requires component-level features")
        if graph.get("positions", "shared") != "shared":
            raise ValueError("official EAP component graph requires shared positions")

        def node_id(node: dict[str, Any]) -> str:
            fields = ("component", "layer", "head", "port", "feature", "position")
            return "|".join(
                f"{field}={node.get(field)}" for field in fields if node.get(field) is not None
            )

        def add_node(
            component: str,
            coordinate_value: ModelCoordinate,
            *,
            layer: int | None = None,
            head: int | None = None,
            port: str | None = None,
        ) -> dict[str, Any]:
            node = {
                "component": component,
                "layer": layer,
                "head": head,
                "port": port,
                "feature": None,
                "position": None,
                "coordinate": coordinate_value.to_dict(),
            }
            node["id"] = node_id(node)
            candidate_nodes.append(node)
            return node

        senders = [
            add_node(
                "embedding",
                ModelCoordinate(ModelComponent.TOKEN_EMBEDDING_OUTPUT),
            )
        ]
        if graph.get("position_embeddings", "omit") == "include":
            senders.append(
                add_node(
                    "position_embedding",
                    ModelCoordinate(ModelComponent.POSITION_EMBEDDING_OUTPUT),
                )
            )

        component_edges: list[dict[str, Any]] = []

        def connect(sender: dict[str, Any], receiver: dict[str, Any]) -> None:
            candidate_edge_rows.append(
                {"sender": sender["id"], "receiver": receiver["id"], "edge_type": "addition"}
            )
            component_edges.append(
                {
                    "id": f"{sender['id']}->{receiver['id']}",
                    "sender": sender["coordinate"],
                    "receiver": receiver["coordinate"],
                }
            )

        for layer in range(runtime.num_layers):
            for head in range(int(runtime.model.cfg.n_heads)):
                for port in ("q", "k", "v"):
                    receiver_node = add_node(
                        "attention",
                        ModelCoordinate(
                            ModelComponent.ATTENTION_INPUT,
                            layer=layer,
                            head=head,
                            port=port,
                        ),
                        layer=layer,
                        head=head,
                        port=port,
                    )
                    for sender_node in senders:
                        connect(sender_node, receiver_node)
            attention_senders = [
                add_node(
                    "attention",
                    ModelCoordinate(
                        ModelComponent.ATTENTION_HEAD_RESULT,
                        layer=layer,
                        head=head,
                    ),
                    layer=layer,
                    head=head,
                    port="result",
                )
                for head in range(int(runtime.model.cfg.n_heads))
            ]
            senders.extend(attention_senders)
            mlp_receiver = add_node(
                "mlp",
                ModelCoordinate(ModelComponent.MLP_INPUT, layer=layer),
                layer=layer,
                port="input",
            )
            for sender_node in senders:
                connect(sender_node, mlp_receiver)
            senders.append(
                add_node(
                    "mlp",
                    ModelCoordinate(ModelComponent.MLP_OUTPUT, layer=layer),
                    layer=layer,
                    port="output",
                )
            )
        output_receiver = add_node(
            "residual",
            ModelCoordinate(ModelComponent.LAYER_OUTPUT, layer=runtime.num_layers - 1),
            layer=runtime.num_layers - 1,
            port="post",
        )
        for sender_node in senders:
            connect(sender_node, output_receiver)
        edge_specs = component_edges
    if edge_specs is None:
        edge_specs = [
            {
                "sender": {"component": "layer.input", "layer": layer},
                "receiver": {"component": "layer.output", "layer": layer},
            }
            for layer in range(runtime.num_layers)
        ]
    if not isinstance(edge_specs, list) or not edge_specs:
        raise ValueError("EAP graph must contain at least one edge")
    if not candidate_nodes:
        coordinate_nodes: dict[str, dict[str, Any]] = {}
        candidate_edge_rows = []
        for item in edge_specs:
            sender_id = f"coordinate:{stable_digest(item['sender'])}"
            receiver_id = f"coordinate:{stable_digest(item['receiver'])}"
            coordinate_nodes[sender_id] = {"id": sender_id, "coordinate": item["sender"]}
            coordinate_nodes[receiver_id] = {"id": receiver_id, "coordinate": item["receiver"]}
            candidate_edge_rows.append(
                {"sender": sender_id, "receiver": receiver_id, "edge_type": "declared"}
            )
        candidate_nodes = [coordinate_nodes[key] for key in sorted(coordinate_nodes)]
    edges: list[tuple[str, ModelCoordinate, ModelCoordinate]] = []
    seen: set[str] = set()
    for item in edge_specs:
        sender, receiver = coordinate(item["sender"]), coordinate(item["receiver"])
        edge_id = str(
            item.get(
                "id",
                f"{sender.component.value}.{sender.layer}->{receiver.component.value}.{receiver.layer}",
            )
        )
        if edge_id in seen:
            raise ValueError("EAP graph contains duplicate edge IDs")
        seen.add(edge_id)
        edges.append((edge_id, sender, receiver))
    all_coordinates = list(
        dict.fromkeys([value for _, sender, receiver in edges for value in (sender, receiver)])
    )
    contributions: dict[str, list[float]] = {edge_id: [] for edge_id, _, _ in edges}

    with shared_runtime._eval_mode(runtime):
        for record in data.records:
            clean_layout = (
                shared_capture._record_layout(data, record, member=params["clean_member"])
            )
            corrupted_layout = shared_capture._record_layout(
                data, record, member=params["corrupted_member"]
            )
            if len(clean_layout.input_ids) != len(corrupted_layout.input_ids):
                raise ValueError("EAP clean and corrupted token lengths must match")
            clean_ids, clean_mask = shared_capture._layout_tensors(runtime, clean_layout)
            corrupted_ids, corrupted_mask = (
                shared_capture._layout_tensors(runtime, corrupted_layout)
            )
            with torch.no_grad():
                corrupted = shared_capture._capture_many(
                    runtime, corrupted_ids, corrupted_mask, all_coordinates
                )
            clean: dict[ModelCoordinate, torch.Tensor] = {}
            with ExitStack() as stack:
                for current in all_coordinates:

                    def observe(
                        value: torch.Tensor,
                        *,
                        key: ModelCoordinate = current,
                        clean: dict[ModelCoordinate, torch.Tensor] = clean,
                    ) -> torch.Tensor:
                        clean[key] = value
                        return value

                    stack.enter_context(runtime.replace(current, observe))
                output = runtime.forward(clean_ids, attention_mask=clean_mask)
                position = clean_layout.valid_positions[-1]
                kind = scorer.get("kind", "target_logit")
                if kind == "target_logit":
                    token_id = scorer.get("target_token_id")
                    if token_id is None and scorer.get("target_field"):
                        token_id = record.get(str(scorer["target_field"]))
                    if token_id is None:
                        raise ValueError("EAP target_logit scorer requires a target token")
                    objective = output.logits[0, position, int(token_id)]
                elif kind == "logit_difference":
                    positive = scorer.get("positive_token_id")
                    negative = scorer.get("negative_token_id")
                    if positive is None and scorer.get("positive_field"):
                        positive = record.get(str(scorer["positive_field"]))
                    if negative is None and scorer.get("negative_field"):
                        negative = record.get(str(scorer["negative_field"]))
                    if isinstance(positive, str):
                        encoded = runtime.tokenizer.encode(positive)
                        if len(encoded) != 1:
                            raise ValueError("EAP positive scorer text must encode to one token")
                        positive = encoded[0]
                    if isinstance(negative, str):
                        encoded = runtime.tokenizer.encode(negative)
                        if len(encoded) != 1:
                            raise ValueError("EAP negative scorer text must encode to one token")
                        negative = encoded[0]
                    if positive is None or negative is None:
                        raise ValueError(
                            "EAP logit_difference scorer requires positive and negative tokens"
                        )
                    objective = (
                        output.logits[0, position, int(positive)]
                        - output.logits[0, position, int(negative)]
                    )
                else:
                    raise ValueError("unsupported differentiable EAP scorer")
                receivers = list(dict.fromkeys(receiver for _, _, receiver in edges))
                gradients = torch.autograd.grad(
                    objective,
                    [clean[value] for value in receivers],
                    retain_graph=False,
                    allow_unused=True,
                )
            gradient_by_coordinate = dict(zip(receivers, gradients, strict=True))
            for edge_id, sender, receiver in edges:
                gradient = gradient_by_coordinate[receiver]
                if gradient is None:
                    value = 0.0
                else:
                    delta = corrupted[sender].to(clean[sender]) - clean[sender].detach()
                    if delta.shape != gradient.shape:
                        raise ValueError("EAP sender delta and receiver gradient shapes differ")
                    value = float((delta * gradient.detach()).sum())
                if not math.isfinite(value):
                    raise ValueError("EAP produced a non-finite edge contribution")
                contributions[edge_id].append(value)
    scores: list[dict[str, Any]] = []
    for edge_id, sender, receiver in edges:
        values = contributions[edge_id]
        score = float(np.mean(np.abs(values)))
        scores.append(
            {
                "edge": edge_id,
                "sender": {"component": sender.component.value, "layer": sender.layer},
                "receiver": {"component": receiver.component.value, "layer": receiver.layer},
                "per_record_contributions": values,
                "score": score,
                "reduction": "mean_absolute",
            }
        )
    ordered = sorted(
        scores,
        key=lambda row: (-float(row["score"]), str(row["edge"])),
    )
    selection = params["selection"]
    if not isinstance(selection, dict) or selection.get("mode") != "top_k":
        raise ValueError("EAP v1 selection must be {mode: top_k, k: ...}")
    kept = ordered[: int(selection["k"])]
    circuit = {
        "edges": [row["edge"] for row in kept],
        "algorithm": "eap-corrupted-minus-clean-dot-clean-gradient/v1",
        "dataset_reduction": "mean_absolute",
        "candidate_graph_fingerprint": stable_digest(
            {"nodes": candidate_nodes, "edges": candidate_edge_rows}
        ),
    }
    circuit["fingerprint"] = stable_digest(circuit)
    return {
        "circuit": _artifact(
            "CircuitGraph",
            circuit,
            step_id,
            "eap.discover_circuit",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
        "attributions": _artifact(
            "EdgeAttributionTable",
            {"rows": ordered},
            step_id,
            "eap.discover_circuit",
            ctx=ctx,
            model=runtime.handle,
            data=data,
        ),
    }


def eap_discover_circuit(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    runtime = shared_runtime._runtime(ctx, inputs)
    with _eap_model_scope(runtime):
        return _eap_discover_circuit_impl(ctx, inputs, params, step_id)
