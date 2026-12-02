# `eap.discover_circuit`

[English](eap_discover_circuit.md) | [中文](eap_discover_circuit_ZH.md)

Select model-graph circuits using edge attribution patching scores.

## Minimal Usage

data must be paired clean/corrupted, each a single window with equal token lengths; backends are toy or transformer_lens. scorer must be differentiable target_logit/logit_difference, with matching provenance fingerprints when present.

**Current limitation:** metric_tokens cannot change scoring positions. For explicit edges with multiple heads/ports, provide unique ids: default IDs combine only component/layer and may collide. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/edge_attribution_patching/eap_ioi_comparison.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: eap_top50
  operator: eap.discover_circuit
  inputs:
    data: $env.data.ioi_pairs
    scorer: $env.assets.ioi_logit_difference_gradient_scorer
  params:
    clean_member: clean
    corrupted_member: corrupted
    selection:
      mode: top_k
      k: 50
    graph:
      attention_inputs: split_qkv
      position_embeddings: omit
      features: component
      positions: shared
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `scorer` | `DifferentiableCircuitScorer` | Yes | `$env.assets.<name>`; see object structure here/the complete configuration. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `attributions` | `EdgeAttributionTable` | Yes; see task-specific differences below |
| `circuit` | `CircuitGraph` | Yes; see task-specific differences below |

circuit is CircuitGraph (selected edge IDs, algorithm, candidate_graph_fingerprint); attributions is EdgeAttributionTable with every edge's per_record_contributions, score, sender, and receiver.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `clean_member` | string | Required | Clean-side paired alias. |
| `corrupted_member` | string | Required | Corrupted-side paired alias, distinct from clean_member. |
| `objective` | `"scorer"` | `"scorer"` | Fixed to scorer: differentiate the scorer's logit objective with respect to receivers. |
| `metric_tokens` | Custom structure (see description) | `"last"` | Execution ignores this Any field; the objective always uses the last valid clean position. |
| `graph` | Custom structure (see description) | Required | Required object: explicit edges:[{id?,sender:{component,layer,...},receiver:{component,layer,...}}], or a TransformerLens component graph; see full syntax below. |
| `score_reduction` | `"mean_absolute"` | `"mean_absolute"` | Fixed to mean_absolute: compute signed per-record edge contributions, then average their absolute values across records. |
| `selection` | Custom structure (see description) | Required | Only {mode:top_k,k:positive integer} is supported; descending scores, then lexicographic edge IDs for ties. k exceeding edge count returns all edges; execution does not guard negative slicing, so ensure k>0. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Captures corrupted/clean senders and clean receiver gradients per record; contribution=sum((corrupted_sender−clean_sender)×gradient_receiver). Sender deltas and receiver gradients must have identical shapes. Selects top k after ranking; this is neither path integration nor actual per-edge pruning validation.

Automatic TransformerLens component-graph example:

```yaml
graph:
  attention_inputs: split_qkv
  position_embeddings: omit  # include adds a positional-embedding sender
  features: component
  positions: shared
selection: {mode: top_k, k: 20}
```

This path allows only attention_inputs:split_qkv, features:component, positions:shared. If graph has no edges and does not activate this path, execution falls back to per-layer layer.input→layer.output chain edges.

scorer: `{kind:target_logit,target_token_id:42}` or target_field referencing a record integer ID; `{kind:logit_difference,positive_token_id:42,negative_token_id:43}`, or positive_field/negative_field referencing IDs or single-token text. target_logit does not convert arbitrary target text into IDs.

### Method References

[*Attribution Patching Outperforms Automated Circuit Discovery*](https://arxiv.org/abs/2310.10348); [`7124ef815b320383f2d29b0e2c2757075ed0c417`](https://github.com/Aaquib111/edge-attribution-patching/commit/7124ef815b320383f2d29b0e2c2757075ed0c417); [`0cf6e462f39de232a021d3ee83984fdc1e5627ab`](https://github.com/Aaquib111/edge-attribution-patching/commit/0cf6e462f39de232a021d3ee83984fdc1e5627ab). This page defines current implementation coverage.

### Source Locations

[src/mi/operators/circuits/eap/operator.py](../../../src/mi/operators/circuits/eap/operator.py); [src/mi/operators/circuits/eap/params.py](../../../src/mi/operators/circuits/eap/params.py); [src/mi/operators/circuits/eap/spec.py](../../../src/mi/operators/circuits/eap/spec.py).
