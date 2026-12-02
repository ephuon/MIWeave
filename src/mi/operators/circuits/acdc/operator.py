from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F

from mi.core.artifacts import Artifact, stable_digest
from mi.data.token_layout import TokenLayout
from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
)
from mi.operators.shared.artifacts import _asset_values
from mi.operators.shared.artifacts import _paper_artifact as _artifact
from mi.operators.shared.inputs import _paper_dataset as _dataset
from mi.operators.shared.inputs import _paper_unwrap as _unwrap
from mi.operators.shared.runtime import _model_scope
from mi.operators.shared.runtime import _paper_runtime as _runtime
from mi.runtime.context import ExecutionContext

_ACDC_REFERENCE_COMMIT = "bc99ace817974b5584b7ee203d596a8e2bbcd399"


def _node_id(node: dict[str, Any]) -> str:
    fields = ("component", "layer", "head", "port", "feature", "position")
    return "|".join(f"{field}={node.get(field)}" for field in fields if node.get(field) is not None)


def _tl_repository_acdc_graph(
    model: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build the fixed ACDC correspondence and repository hook traversal."""
    nodes: list[dict[str, Any]] = []
    nodes_by_hook: dict[str, list[dict[str, Any]]] = {}
    edges: list[dict[str, Any]] = []

    def add_node(
        component: str,
        *,
        hook: str,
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
            "_hook": hook,
            "_index": len(nodes),
        }
        node["id"] = _node_id(node)
        nodes.append(node)
        nodes_by_hook.setdefault(hook, []).append(node)
        return node

    def connect(sender: dict[str, Any], receiver: dict[str, Any], edge_type: str) -> None:
        edges.append(
            {
                "sender": sender["id"],
                "receiver": receiver["id"],
                "edge_type": edge_type,
                "_sender_hook": sender["_hook"],
                "_receiver_hook": receiver["_hook"],
                "_sender_head": sender.get("head"),
                "_sender_feature": None,
                "_sender_position": None,
                "_receiver_head": receiver.get("head"),
                "_receiver_feature": None,
                "_receiver_position": None,
                "_sender_index": sender["_index"],
                "_receiver_index": receiver["_index"],
            }
        )

    last_layer = int(model.cfg.n_layers) - 1
    final_residual = add_node(
        "residual",
        layer=last_layer,
        port="post",
        hook=f"blocks.{last_layer}.hook_resid_post",
    )
    downstream = [final_residual]
    for layer in range(last_layer, -1, -1):
        if not bool(model.cfg.attn_only):
            mlp_output = add_node(
                "mlp", layer=layer, port="output", hook=f"blocks.{layer}.hook_mlp_out"
            )
            for receiver in downstream:
                connect(mlp_output, receiver, "addition")
            mlp_input = add_node(
                "mlp", layer=layer, port="input", hook=f"blocks.{layer}.hook_mlp_in"
            )
            connect(mlp_input, mlp_output, "placeholder")
            downstream.append(mlp_input)

        new_downstream: list[dict[str, Any]] = []
        for head in range(int(model.cfg.n_heads) - 1, -1, -1):
            attention_result = add_node(
                "attention",
                layer=layer,
                head=head,
                port="result",
                hook=f"blocks.{layer}.attn.hook_result",
            )
            for receiver in downstream:
                connect(attention_result, receiver, "addition")
            for port in "qkv":
                projection = add_node(
                    "attention_projection",
                    layer=layer,
                    head=head,
                    port=port,
                    hook=f"blocks.{layer}.attn.hook_{port}",
                )
                attention_input = add_node(
                    "attention",
                    layer=layer,
                    head=head,
                    port=port,
                    hook=f"blocks.{layer}.hook_{port}_input",
                )
                connect(projection, attention_result, "placeholder")
                connect(attention_input, projection, "direct")
                new_downstream.append(attention_input)
        downstream.extend(new_downstream)

    embedding = add_node("embedding", hook="blocks.0.hook_resid_pre")
    for receiver in downstream:
        connect(embedding, receiver, "addition")
    hook_names = set(nodes_by_hook)
    probe = torch.arange(
        min(10, int(model.cfg.d_vocab)), device=next(model.parameters()).device
    ).unsqueeze(0)
    with torch.inference_mode():
        _, cache = model.run_with_cache(probe, names_filter=list(hook_names))
    traversal_hooks = [name for name in reversed(list(cache.keys())) if name in hook_names]
    if set(traversal_hooks) != hook_names:
        missing = sorted(hook_names.difference(traversal_hooks))
        raise ValueError(f"ACDC traversal probe did not execute hooks: {missing}")
    traversal_nodes = [node for hook in traversal_hooks for node in nodes_by_hook[hook]]
    public_nodes = [
        {key: value for key, value in node.items() if not key.startswith("_")}
        for node in traversal_nodes
    ]
    return public_nodes, edges


def _uses_repository_acdc_graph(params: dict[str, Any]) -> bool:
    graph = params.get("graph") or {}
    return (
        graph.get("attention_inputs", "split_qkv") == "split_qkv"
        and graph.get("positions", "shared") == "shared"
        and graph.get("features", "component") == "component"
        and graph.get("position_embeddings", "omit") == "omit"
    )


def _acdc_repository_all_edges_order(
    edges: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Mirror the fixed repository's nested ``all_edges()`` insertion order."""
    grouped: dict[
        str | None,
        dict[str, dict[str | None, dict[str, dict[str, Any]]]],
    ] = {}
    for edge in edges:
        receiver_hook = edge["_receiver_hook"]
        receiver = edge["receiver"]
        sender_hook = edge["_sender_hook"]
        sender = edge["sender"]
        by_receiver = grouped.setdefault(receiver_hook, {})
        by_sender_hook = by_receiver.setdefault(receiver, {})
        by_sender = by_sender_hook.setdefault(sender_hook, {})
        if sender in by_sender:
            raise ValueError(f"duplicate ACDC edge: {sender} -> {receiver}")
        by_sender[sender] = edge
    return [
        edge
        for by_receiver in grouped.values()
        for by_sender_hook in by_receiver.values()
        for by_sender in by_sender_hook.values()
        for edge in by_sender.values()
    ]


def _tl_graph(
    model: Any,
    params: dict[str, Any],
    sequence_length: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    graph = params.get("graph") or {}
    if _uses_repository_acdc_graph(params):
        return _tl_repository_acdc_graph(model)
    positions: list[int | None] = (
        list(range(sequence_length)) if graph.get("positions", "shared") == "all_valid" else [None]
    )
    features: list[int | None] = (
        list(range(int(model.cfg.d_model)))
        if graph.get("features", "component") == "individual"
        else [None]
    )
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    def add_node(
        component: str,
        *,
        layer: int | None = None,
        head: int | None = None,
        port: str | None = None,
        feature: int | None = None,
        position: int | None = None,
        hook: str | None = None,
    ) -> dict[str, Any]:
        if component == "embedding":
            coordinate = ModelCoordinate(
                ModelComponent.TOKEN_EMBEDDING_OUTPUT,
                feature=feature,
                position=position,
            )
        elif component == "position_embedding":
            coordinate = ModelCoordinate(
                ModelComponent.POSITION_EMBEDDING_OUTPUT,
                feature=feature,
                position=position,
            )
        elif component == "residual":
            coordinate = ModelCoordinate(
                ModelComponent.LAYER_INPUT if port == "pre" else ModelComponent.LAYER_OUTPUT,
                layer=layer,
                feature=feature,
                position=position,
            )
        elif component == "attention" and port == "result":
            coordinate = ModelCoordinate(
                ModelComponent.ATTENTION_HEAD_RESULT,
                layer=layer,
                head=head,
                feature=feature,
                position=position,
            )
        elif component == "attention":
            coordinate = ModelCoordinate(
                ModelComponent.ATTENTION_INPUT,
                layer=layer,
                head=head,
                port=port,
                feature=feature,
                position=position,
            )
        elif component == "mlp":
            coordinate = ModelCoordinate(
                ModelComponent.MLP_INPUT if port == "input" else ModelComponent.MLP_OUTPUT,
                layer=layer,
                feature=feature,
                position=position,
            )
        else:
            coordinate = ModelCoordinate(ModelComponent.MODEL_OUTPUT)
        node = {
            "component": component,
            "layer": layer,
            "head": head,
            "port": port,
            "feature": feature,
            "position": position,
            "coordinate": coordinate.to_dict(),
            "_hook": hook,
            "_index": len(nodes),
        }
        node["id"] = _node_id(node)
        nodes.append(node)
        return node

    def connect(
        sender: dict[str, Any],
        receiver: dict[str, Any],
        edge_type: str,
    ) -> None:
        edges.append(
            {
                "sender": sender["id"],
                "receiver": receiver["id"],
                "edge_type": edge_type,
                "_sender_hook": sender["_hook"],
                "_receiver_hook": receiver["_hook"],
                "_sender_head": sender.get("head"),
                "_sender_feature": sender.get("feature"),
                "_sender_position": sender.get("position"),
                "_receiver_head": receiver.get("head"),
                "_receiver_feature": receiver.get("feature"),
                "_receiver_position": receiver.get("position"),
                "_sender_index": sender["_index"],
                "_receiver_index": receiver["_index"],
            }
        )

    embedding_nodes = [
        add_node(
            "embedding",
            feature=feature,
            position=position,
            hook="hook_embed",
        )
        for position in positions
        for feature in features
    ]
    previous = list(embedding_nodes)
    if graph.get("position_embeddings", "omit") == "include":
        previous.extend(
            add_node(
                "position_embedding",
                feature=feature,
                position=position,
                hook="hook_pos_embed",
            )
            for position in positions
            for feature in features
        )
    for layer in range(int(model.cfg.n_layers)):
        residual = [
            add_node(
                "residual",
                layer=layer,
                port="pre",
                feature=feature,
                position=position,
                hook=f"blocks.{layer}.hook_resid_pre",
            )
            for position in positions
            for feature in features
        ]
        for receiver in residual:
            for sender in previous:
                if sender["position"] == receiver["position"] and (
                    receiver["feature"] is None or sender["feature"] == receiver["feature"]
                ):
                    connect(
                        sender,
                        receiver,
                        "addition" if layer == 0 else "direct",
                    )
        attention_inputs: list[dict[str, Any]] = []
        ports = (
            ["q", "k", "v"]
            if graph.get("attention_inputs", "split_qkv") == "split_qkv"
            else ["combined"]
        )
        attention_input_features: list[int | None] = (
            list(range(int(model.cfg.d_model)))
            if graph.get("features", "component") == "individual"
            else [None]
        )
        attention_input_heads: list[int | None] = (
            list(range(int(model.cfg.n_heads))) if ports != ["combined"] else [None]
        )
        for head in attention_input_heads:
            for port in ports:
                for position in positions:
                    for feature in attention_input_features:
                        node = add_node(
                            "attention",
                            layer=layer,
                            head=head,
                            port=port,
                            feature=feature,
                            position=position,
                            hook=(
                                f"blocks.{layer}.hook_resid_pre"
                                if port == "combined"
                                else f"blocks.{layer}.hook_{port}_input"
                            ),
                        )
                        attention_inputs.append(node)
                        for sender in residual:
                            if sender["position"] == position:
                                connect(sender, node, "direct")
        attention_results = []
        for head in range(int(model.cfg.n_heads)):
            for position in positions:
                for feature in features:
                    node = add_node(
                        "attention",
                        layer=layer,
                        head=head,
                        port="result",
                        feature=feature,
                        position=position,
                        hook=f"blocks.{layer}.attn.hook_result",
                    )
                    attention_results.append(node)
                    for sender in attention_inputs:
                        if sender["head"] in {None, head} and sender["position"] == position:
                            connect(sender, node, "placeholder")
        mlp_inputs = [
            add_node(
                "mlp",
                layer=layer,
                port="input",
                feature=feature,
                position=position,
                hook=f"blocks.{layer}.hook_mlp_in",
            )
            for position in positions
            for feature in features
        ]
        for receiver in mlp_inputs:
            for sender in residual:
                if sender["position"] == receiver["position"] and (
                    receiver["feature"] is None or sender["feature"] == receiver["feature"]
                ):
                    connect(sender, receiver, "direct")
        mlp_nodes = [
            add_node(
                "mlp",
                layer=layer,
                port="output",
                feature=feature,
                position=position,
                hook=f"blocks.{layer}.hook_mlp_out",
            )
            for position in positions
            for feature in features
        ]
        for receiver in mlp_nodes:
            for sender in mlp_inputs:
                if sender["position"] == receiver["position"] and (
                    receiver["feature"] is None or sender["feature"] == receiver["feature"]
                ):
                    connect(sender, receiver, "placeholder")
        residual_post = [
            add_node(
                "residual",
                layer=layer,
                port="post",
                feature=feature,
                position=position,
                hook=f"blocks.{layer}.hook_resid_post",
            )
            for position in positions
            for feature in features
        ]
        for receiver in residual_post:
            for sender in residual:
                if sender["position"] == receiver["position"] and (
                    receiver["feature"] is None or sender["feature"] == receiver["feature"]
                ):
                    connect(sender, receiver, "addition")
            for sender in attention_results:
                if sender["position"] == receiver["position"] and (
                    receiver["feature"] is None or sender["feature"] == receiver["feature"]
                ):
                    connect(sender, receiver, "addition")
            for sender in mlp_nodes:
                if sender["position"] == receiver["position"] and (
                    receiver["feature"] is None or sender["feature"] == receiver["feature"]
                ):
                    connect(sender, receiver, "addition")
        previous = residual_post
    output = add_node("output", hook=None)
    for sender in previous:
        connect(sender, output, "placeholder")
    public_nodes = [
        {key: value for key, value in node.items() if not key.startswith("_")} for node in nodes
    ]
    return public_nodes, edges


def _tl_activation_index(
    value: torch.Tensor,
    *,
    head: int | None,
    feature: int | None,
    position: int | None,
) -> tuple[Any, ...]:
    positions: Any = slice(None) if position is None else position
    if value.ndim == 4:
        heads: Any = slice(None) if head is None else head
        features: Any = slice(None) if feature is None else feature
        return (slice(None), positions, heads, features)
    if value.ndim == 3:
        features = slice(None) if feature is None else feature
        return (slice(None), positions, features)
    raise ValueError("ACDC hook activation has an unsupported rank")


def _acdc_prepared_batches(
    prepared: list[tuple[dict[str, Any], list[int], list[int]]],
    params: dict[str, Any],
) -> list[list[tuple[dict[str, Any], list[int], list[int]]]]:
    lengths = {len(clean_ids) for _, clean_ids, _ in prepared}
    if (
        _uses_repository_acdc_graph(params)
        and params.get("objective", "kl_divergence") == "kl_divergence"
        and params.get("metric_tokens", "last") == "last"
        and len(lengths) == 1
    ):
        return [prepared]
    return [[item] for item in prepared]


def _recompose_acdc_receiver(
    corrupted_receiver: torch.Tensor,
    sender_pairs: list[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    result = corrupted_receiver.clone()
    for online_sender, corrupted_sender in sender_pairs:
        if online_sender.shape != corrupted_sender.shape:
            raise ValueError("ACDC sender contribution shapes do not match")
        result = result + online_sender - corrupted_sender
    return result


def _acdc_decision(effect: float, threshold: float) -> str:
    return "prune" if effect < threshold else "keep"


def _enable_acdc_graph_hooks(model: Any) -> None:
    model.set_use_attn_result(True)
    model.set_use_split_qkv_input(True)
    model.set_use_hook_mlp_in(True)


def _acdc_discover_circuit_impl(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    data, runtime = _dataset(inputs), _runtime(ctx, inputs)
    if runtime.handle.identity.backend == "toy":
        # Retain the original deterministic Toy Golden as a unit-level fallback.
        from mi.operators.circuits.acdc.toy import acdc_discover_circuit as toy_acdc

        return toy_acdc(ctx, inputs, params, step_id)
    if runtime.handle.identity.backend != "transformer_lens":
        raise ValueError("ACDC requires the transformer_lens backend")
    model = runtime.model
    _enable_acdc_graph_hooks(model)
    clean_member = params.get("clean_member")
    corrupted_member = params.get("corrupted_member")
    patch_source = str(params.get("patch_source", "corrupted"))
    prepared = []
    lengths = set()
    for record in data.records:
        value = record["input"]
        if not isinstance(value, dict) or clean_member not in value:
            raise ValueError("ACDC corrupted patching requires paired input")
        layouts = data.layouts.get(record["id"])
        if not isinstance(layouts, dict):
            raise ValueError("ACDC paired input has no materialized token layouts")
        layouts_for_record: dict[str, Any] = layouts

        def member_ids(member: Any, layouts_map: dict[str, Any] = layouts_for_record) -> list[int]:
            chunks = layouts_map.get(member)
            if not isinstance(chunks, tuple) or len(chunks) != 1:
                raise ValueError("ACDC input member requires exactly one tokenized chunk")
            layout = chunks[0]
            if not isinstance(layout, TokenLayout):
                raise TypeError("ACDC input member layout is not a TokenLayout")
            return [
                token
                for token, attended in zip(layout.input_ids, layout.attention_mask, strict=True)
                if attended
            ]

        clean_ids = member_ids(clean_member)
        if patch_source == "corrupted":
            if corrupted_member not in value:
                raise ValueError("ACDC corrupted member is missing")
            corrupted_ids = member_ids(corrupted_member)
            if len(clean_ids) != len(corrupted_ids):
                raise ValueError("ACDC clean/corrupted token sequences must align")
        else:
            corrupted_ids = clean_ids
        lengths.add(len(clean_ids))
        prepared.append((record, clean_ids, corrupted_ids))
    if not prepared:
        raise ValueError("ACDC requires non-empty paired data")
    if (params.get("graph") or {}).get("positions", "shared") == "all_valid" and len(lengths) != 1:
        raise ValueError("all_valid graph positions require equal clean lengths")
    sequence_length = next(iter(lengths)) if len(lengths) == 1 else min(lengths)
    nodes, internal_edges = _tl_graph(model, params, sequence_length)
    if not internal_edges:
        raise ValueError("ACDC candidate graph has no edges")
    candidate_edges = [
        edge
        for edge in internal_edges
        if edge["edge_type"] != "placeholder" and edge["_receiver_hook"] is not None
    ]
    hook_names = sorted(
        {
            hook_name
            for edge in internal_edges
            for hook_name in (edge["_sender_hook"], edge["_receiver_hook"])
            if hook_name is not None
        }
    )
    metric_tokens = params.get("metric_tokens", "last")
    prepared_batches = _acdc_prepared_batches(prepared, params)
    prepared_runs = []
    with _model_scope(runtime), torch.inference_mode():
        for batch in prepared_batches:
            batch_clean_ids = [item[1] for item in batch]
            batch_corrupted_ids = [item[2] for item in batch]
            clean_tokens = torch.tensor(batch_clean_ids, dtype=torch.long, device=runtime.device)
            corrupted_tokens = torch.tensor(
                batch_corrupted_ids, dtype=torch.long, device=runtime.device
            )
            clean_logits, clean_cache = model.run_with_cache(clean_tokens, names_filter=hook_names)
            _, corrupted_cache = model.run_with_cache(corrupted_tokens, names_filter=hook_names)
            prepared_runs.append(
                {
                    "records": [item[0] for item in batch],
                    "clean_ids": batch_clean_ids,
                    "clean_tokens": clean_tokens,
                    "clean_logits": clean_logits,
                    "clean_cache": clean_cache,
                    "corrupted_cache": corrupted_cache,
                    "record_count": len(batch),
                }
            )

        incoming_by_hook: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for edge in candidate_edges:
            incoming_by_hook[edge["_receiver_hook"]][edge["receiver"]].append(edge)

        def loss_for(run: dict[str, Any], removed: list[dict[str, Any]]) -> float:
            removed_keys = {(edge["sender"], edge["receiver"]) for edge in removed}
            online_cache: dict[str, torch.Tensor] = {}
            hooks = []
            for hook_name in hook_names:

                def route(
                    value: torch.Tensor,
                    hook: Any,
                    hook_name: str = hook_name,
                ) -> torch.Tensor:
                    del hook
                    candidate = value.clone()
                    for receiver_edges in incoming_by_hook.get(hook_name, {}).values():
                        first = receiver_edges[0]
                        receiver_index = _tl_activation_index(
                            candidate,
                            head=first["_receiver_head"],
                            feature=first["_receiver_feature"],
                            position=first["_receiver_position"],
                        )
                        if first["edge_type"] == "direct":
                            if all(
                                (edge["sender"], edge["receiver"]) in removed_keys
                                for edge in receiver_edges
                            ):
                                corrupted = run["corrupted_cache"][hook_name]
                                if patch_source == "zero":
                                    corrupted = torch.zeros_like(corrupted)
                                candidate[receiver_index] = corrupted[receiver_index]
                            continue
                        corrupted_receiver = run["corrupted_cache"][hook_name]
                        if patch_source == "zero":
                            corrupted_receiver = torch.zeros_like(corrupted_receiver)
                        sender_pairs = []
                        for edge in receiver_edges:
                            if (edge["sender"], edge["receiver"]) in removed_keys:
                                continue
                            sender_hook = edge["_sender_hook"]
                            if sender_hook not in online_cache:
                                raise ValueError(
                                    f"ACDC sender {sender_hook} was not cached before "
                                    f"receiver {hook_name}"
                                )
                            sender_index = _tl_activation_index(
                                online_cache[sender_hook],
                                head=edge["_sender_head"],
                                feature=edge["_sender_feature"],
                                position=edge["_sender_position"],
                            )
                            corrupted_sender = run["corrupted_cache"][sender_hook]
                            if patch_source == "zero":
                                corrupted_sender = torch.zeros_like(corrupted_sender)
                            sender_pairs.append(
                                (
                                    online_cache[sender_hook][sender_index],
                                    corrupted_sender[sender_index],
                                )
                            )
                        candidate[receiver_index] = _recompose_acdc_receiver(
                            corrupted_receiver[receiver_index], sender_pairs
                        )
                    online_cache[hook_name] = candidate.detach().clone()
                    return candidate

                hooks.append((hook_name, route))
            candidate = model.run_with_hooks(
                run["clean_tokens"],
                fwd_hooks=hooks,
                return_type="logits",
            )
            if params.get("objective", "kl_divergence") == "scorer":
                scorer = _unwrap(inputs.get("scorer"))
                if not isinstance(scorer, dict):
                    raise ValueError("v1 ACDC scorer must be a typed scorer asset")
                record = run["records"][0]
                if scorer.get("kind") == "logit_difference":
                    correct = int(record[scorer["correct_field"]])
                    incorrect = int(record[scorer["incorrect_field"]])
                    return float(-(candidate[0, -1, correct] - candidate[0, -1, incorrect]))
                if scorer.get("kind") == "target_logit":
                    target = record.get(scorer.get("target_field"))
                    if scorer.get("target_encoding") == "single_token_text":
                        encoded = runtime.tokenizer.encode(str(target), add_special_tokens=False)
                        if len(encoded) != 1:
                            raise ValueError("ACDC target text must encode to exactly one token")
                        target = encoded[0]
                    if not isinstance(target, int) or isinstance(target, bool):
                        raise ValueError("ACDC target_logit scorer requires an integer target")
                    return float(-candidate[0, -1, target])
                raise ValueError("v1 ACDC scorer kind is unsupported")
            if metric_tokens == "last":
                positions = [-1]
            elif metric_tokens == "all_valid":
                positions = list(range(len(run["clean_ids"][0])))
            elif isinstance(metric_tokens, int):
                positions = [metric_tokens]
            else:
                positions = list(metric_tokens)
            if run["record_count"] == 1:
                clean_logits = run["clean_logits"][0, positions]
                candidate_logits = candidate[0, positions]
            else:
                clean_logits = run["clean_logits"][:, positions]
                candidate_logits = candidate[:, positions]
            clean_log = F.log_softmax(clean_logits.float(), dim=-1)
            candidate_log = F.log_softmax(candidate_logits.float(), dim=-1)
            return float(F.kl_div(candidate_log, clean_log.exp(), reduction="batchmean"))

        record_count = len(prepared)

        def mean_loss(removed_edges: list[dict[str, Any]]) -> float:
            return (
                sum(
                    loss_for(run, removed_edges) * int(run["record_count"]) for run in prepared_runs
                )
                / record_count
            )

        baseline_loss = mean_loss([])
        if not math.isfinite(baseline_loss):
            raise ValueError("ACDC clean baseline objective is non-finite")
        if (
            params.get("objective", "kl_divergence") == "kl_divergence"
            and abs(baseline_loss) > 1e-6
        ):
            raise ValueError("ACDC complete clean graph must have zero KL")
        removed: list[dict[str, Any]] = []
        active_ids = {id(edge) for edge in candidate_edges}
        present_ids = {id(edge) for edge in internal_edges}
        rows: list[dict[str, Any]] = []
        threshold = float(params["threshold"])
        incoming: dict[str, list[dict[str, Any]]] = defaultdict(list)
        outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for edge in internal_edges:
            incoming[edge["receiver"]].append(edge)
            outgoing[edge["sender"]].append(edge)
        final_node = f"component=residual|layer={int(model.cfg.n_layers) - 1}|port=post"

        def is_active(edge: dict[str, Any]) -> bool:
            return id(edge) in present_ids

        def connected_to_output(node_id: str) -> bool:
            return node_id == final_node or any(is_active(edge) for edge in outgoing[node_id])

        progress = ctx.track(nodes, label="acdc_nodes", unit="nodes")
        for node in progress:
            node_id = str(node["id"])
            if node["component"] == "embedding":
                continue
            node_incoming = incoming[node_id]
            if not connected_to_output(node_id):
                for edge in list(node_incoming):
                    edge_id = id(edge)
                    if edge_id not in present_ids:
                        continue
                    present_ids.remove(edge_id)
                    if edge_id in active_ids:
                        active_ids.remove(edge_id)
                        removed.append(edge)
                continue
            if any(
                edge["edge_type"] == "placeholder" and is_active(edge) for edge in node_incoming
            ):
                continue
            for edge in list(node_incoming):
                if id(edge) not in active_ids:
                    continue
                current = mean_loss(removed)
                candidate_removed = [*removed, edge]
                candidate = mean_loss(candidate_removed)
                effect = candidate - current
                decision = _acdc_decision(effect, threshold)
                if decision == "prune":
                    removed.append(edge)
                    active_ids.remove(id(edge))
                    present_ids.remove(id(edge))
                rows.append(
                    {
                        "test_index": len(rows),
                        "sender": edge["sender"],
                        "receiver": edge["receiver"],
                        "current_loss": current,
                        "candidate_loss": candidate,
                        "effect": effect,
                        "decision": decision,
                        "remaining_edge_count": len(active_ids),
                    }
                )
    public_candidates = [{"sender": row["sender"], "receiver": row["receiver"]} for row in rows]
    final_edge_source = (
        _acdc_repository_all_edges_order(internal_edges)
        if _uses_repository_acdc_graph(params)
        else candidate_edges
    )
    search_active = [
        {"sender": edge["sender"], "receiver": edge["receiver"]}
        for edge in final_edge_source
        if id(edge) in active_ids
    ]
    postprocess_removed: list[dict[str, str]] = []
    if params.get("postprocess", "none") == "input_output_paths":
        sources = {
            node["id"] for node in nodes if node["component"] in {"embedding", "position_embedding"}
        }
        targets = {node["id"] for node in nodes if node["component"] == "output"}
        forward = set(sources)
        changed = True
        while changed:
            changed = False
            for edge in search_active:
                if edge["sender"] in forward and edge["receiver"] not in forward:
                    forward.add(edge["receiver"])
                    changed = True
        backward = set(targets)
        changed = True
        while changed:
            changed = False
            for edge in reversed(search_active):
                if edge["receiver"] in backward and edge["sender"] not in backward:
                    backward.add(edge["sender"])
                    changed = True
        public_active = [
            edge
            for edge in search_active
            if edge["sender"] in forward and edge["receiver"] in backward
        ]
        postprocess_removed = [edge for edge in search_active if edge not in public_active]
    else:
        public_active = search_active
    graph_config = params.get("graph") or {}
    graph_identity = {"graph": graph_config, "nodes": nodes, "edges": public_candidates}
    objective_identity = {
        "objective": params.get("objective", "kl_divergence"),
        "metric_tokens": params.get("metric_tokens", "last"),
        "scorer": getattr(inputs.get("scorer"), "fingerprint", None),
    }
    discovery_identity = {
        "graph": stable_digest(graph_identity),
        "threshold": float(params["threshold"]),
        "baseline_loss": baseline_loss,
        "patch_source": patch_source,
        "parent_order": params.get("parent_order") or {"head_index": "descending"},
        "postprocess": params.get("postprocess", "none"),
        "active": public_active,
    }
    graph_fingerprint = stable_digest(graph_identity)
    common = {
        "parity_reference": {
            "repository": "ArthurConmy/Automatic-Circuit-Discovery",
            "commit": _ACDC_REFERENCE_COMMIT,
        },
        "model_fingerprint": runtime.handle.fingerprint,
        "data_fingerprint": data.fingerprint,
        "objective_fingerprint": stable_digest(objective_identity),
        "graph_fingerprint": graph_fingerprint,
        "discovery_fingerprint": stable_digest(discovery_identity),
        "graph": graph_config,
        "nodes": nodes,
    }
    circuit = {
        **common,
        "discovery": {
            "patch_source": patch_source,
            "threshold": float(params["threshold"]),
            "parent_order": params.get("parent_order") or {"head_index": "descending"},
            "postprocess": params.get("postprocess", "none"),
        },
        "candidate_edges": public_candidates,
        "edges": public_active,
    }
    decisions = {
        **common,
        "objective": params.get("objective", "kl_divergence"),
        "patch_source": patch_source,
        "parent_order": params.get("parent_order") or {"head_index": "descending"},
        "postprocess": params.get("postprocess", "none"),
        "threshold": float(params["threshold"]),
        "baseline_loss": baseline_loss,
        "initial_edge_count": len(candidate_edges),
        "search_final_edge_count": len(search_active),
        "final_edge_count": len(public_active),
        "postprocess_removed_edges": postprocess_removed,
        "rows": rows,
    }
    return {
        "circuit": _artifact(
            "CircuitGraph",
            circuit,
            step_id,
            "acdc.discover_circuit",
            runtime=runtime,
            data=data,
            assets=_asset_values(inputs.get("scorer")),
            coordinate_fingerprint=graph_fingerprint,
        ),
        "decisions": _artifact(
            "EdgeDecisionTable",
            decisions,
            step_id,
            "acdc.discover_circuit",
            runtime=runtime,
            data=data,
            assets=_asset_values(inputs.get("scorer")),
            coordinate_fingerprint=graph_fingerprint,
        ),
    }


def acdc_discover_circuit(
    ctx: ExecutionContext, inputs: dict[str, Any], params: dict[str, Any], step_id: str
) -> dict[str, Artifact]:
    """Run ACDC while restoring TransformerLens hook-configuration flags on every path."""
    runtime = _runtime(ctx, inputs)
    if runtime.handle.identity.backend != "transformer_lens":
        return _acdc_discover_circuit_impl(ctx, inputs, params, step_id)
    model = runtime.model
    original = (
        bool(model.cfg.use_attn_result),
        bool(model.cfg.use_split_qkv_input),
        bool(model.cfg.use_hook_mlp_in),
    )
    try:
        return _acdc_discover_circuit_impl(ctx, inputs, params, step_id)
    finally:
        model.set_use_attn_result(original[0])
        model.set_use_split_qkv_input(original[1])
        model.set_use_hook_mlp_in(original[2])
