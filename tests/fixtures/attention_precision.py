import torch


def failed_fp16_attention_values():
    """Observed L3 reduced-00, layer 31, head 17, query 5 (2026-10-09)."""
    values = torch.eye(15, dtype=torch.float64).unsqueeze(0)
    values[0, 5, :6] = torch.tensor(
        [
            0.38330078125,
            0.0021762847900390625,
            0.0133819580078125,
            0.0008306503295898438,
            0.09918212890625,
            0.50146484375,
        ],
        dtype=torch.float64,
    )
    return values


def attention_score_params():
    return {
        "query_reduction": "sum",
        "head_aggregation": "mean_before_scoring",
        "threshold_rule": "mean_multiplier",
        "key_baseline": "mean",
        "threshold_multiplier": 0.01,
        "comparison": "gt",
        "top_k_keys": 15,
    }
