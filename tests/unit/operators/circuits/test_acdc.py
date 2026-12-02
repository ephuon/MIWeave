from types import SimpleNamespace

import torch

from mi.operators.circuits.acdc.operator import (
    _acdc_decision,
    _tl_repository_acdc_graph,
)


def test_acdc_threshold_equality_is_retained() -> None:
    assert _acdc_decision(0.125, 0.125) == "keep"
    assert _acdc_decision(0.124999, 0.125) == "prune"


def test_acdc_repository_graph_has_fixed_gpt2_small_edge_count_and_order() -> None:
    class Model:
        cfg = SimpleNamespace(n_layers=12, n_heads=12, attn_only=False, d_vocab=10)

        def parameters(self):
            yield torch.nn.Parameter(torch.zeros(1))

        def run_with_cache(self, _tokens, *, names_filter):
            return None, {name: torch.zeros(1) for name in names_filter}

    _nodes, edges = _tl_repository_acdc_graph(Model())
    candidates = [edge for edge in edges if edge["edge_type"] != "placeholder"]

    assert len(candidates) == 32923
    final_inputs = [
        edge for edge in candidates if edge["receiver"] == "component=residual|layer=11|port=post"
    ]
    assert [
        {"sender": edge["sender"], "receiver": edge["receiver"]} for edge in final_inputs[:3]
    ] == [
        {
            "sender": "component=mlp|layer=11|port=output",
            "receiver": "component=residual|layer=11|port=post",
        },
        {
            "sender": "component=attention|layer=11|head=11|port=result",
            "receiver": "component=residual|layer=11|port=post",
        },
        {
            "sender": "component=attention|layer=11|head=10|port=result",
            "receiver": "component=residual|layer=11|port=post",
        },
    ]
