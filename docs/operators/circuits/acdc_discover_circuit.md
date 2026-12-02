# `acdc.discover_circuit`

[English](acdc_discover_circuit.md) | [中文](acdc_discover_circuit_ZH.md)

Discover sparse behavior-preserving circuits through causal edge pruning.

## Minimal Usage

Real graph search uses transformer_lens; data must be paired with one window per side and equal clean/corrupted valid lengths. toy only checks a fixed simplified chain graph.

**Current limitation:** the default split_qkv+omit+component+shared graph ends at component:residual, while input_output_paths seeks component:output, potentially deleting every edge. Use postprocess:none currently. toy does not implement full real-backend scorer/graph/metric_tokens semantics. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformer_lens`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../tests/golden/acdc.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: discover
  operator: acdc.discover_circuit
  inputs:
    data: $env.data.pairs
  params:
    clean_member: clean
    corrupted_member: corrupted
    threshold: 0.01
    postprocess: input_output_paths
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `data` | `DatasetView` | Yes | `$env.data.<name>`; see record fields and spans above. |
| `model` | `ModelHandle` | No | Omit for the default model, or reference a named/previously derived model. |
| `scorer` | `Asset` | No | `$env.assets.<name>`; see object structure here/the complete configuration. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `circuit` | `CircuitGraph` | Yes; see task-specific differences below |
| `decisions` | `EdgeDecisionTable` | Yes; see task-specific differences below |

On real backends, circuit is CircuitGraph (nodes/candidate_edges/edges/discovery and fingerprints); decisions is EdgeDecisionTable with current_loss, candidate_loss, effect, and decision rows. toy uses a simplified candidate_edges/kept_edges circuit layout.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Reads the model or temporarily intervenes during forwards without persistently updating language-model weights. Numerical and execution details follow below.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `clean_member` | string or null | `null` | Clean-side paired alias; real backends require valid clean_member even with patch_source:zero. |
| `corrupted_member` | string or null | `null` | Corrupted-side paired alias; required for corrupted patches and distinct from clean_member. |
| `objective` | `"kl_divergence"` / `"scorer"` | `"kl_divergence"` | kl_divergence compares KL(clean\|\|pruned); scorer uses negative target_logit or negative logit_difference as loss. |
| `metric_tokens` | `"last"` / `"all_valid"` or integer; ≥0 or list[integer; ≥0] or null | `"last"` | KL scoring positions: last/all_valid or valid nonnegative physical indices. Avoid null: execution attempts to iterate it. The scorer branch always uses the last position and ignores this parameter. |
| `patch_source` | `"corrupted"` / `"zero"` | `"corrupted"` | corrupted uses corrupted-side activations as the removed-edge baseline; zero uses zeros. Real backends still require paired data with clean_member. |
| `threshold` | number; >0.0 | Required | Positive threshold; prune if signed candidate-removal loss increase is strictly < threshold, otherwise keep; no absolute value. |
| `parent_order` | `ACDCParentOrderParams` object (see nested definitions) | `{"head_index":"descending"}` | Object head_index:descending/ascending; real graph construction currently records it without changing search order. |
| `postprocess` | `"none"` / `"input_output_paths"` | `"none"` | none returns retained edges directly; input_output_paths subsequently filters input→output paths, subject to the default repository graph's output-node recognition limitation below. |
| `graph` | `ACDCGraphParams` object (see nested definitions) | `{"attention_inputs":"split_qkv","position_embeddings":"omit","features":"component","positions":"shared"}` | Graph-construction object: attention_inputs, position_embeddings, features, positions; see nested definitions. |

## Advanced Usage (Usually Not Needed)

### Nested Parameter Definitions

#### `ACDCGraphParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `attention_inputs` | `"split_qkv"` / `"combined"` | `"split_qkv"` | split_qkv creates separate Q/K/V receiver nodes; combined merges attention inputs. |
| `position_embeddings` | `"omit"` / `"include"` | `"omit"` | omit excludes a separate positional-embedding sender; include adds it. |
| `features` | `"component"` / `"individual"` | `"component"` | component builds component-level graphs; individual expands residual feature dimensions. |
| `positions` | `"shared"` / `"all_valid"` | `"shared"` | shared shares graph edges across tokens; all_valid expands valid positions and requires equal clean lengths. |

#### `ACDCParentOrderParams`

| Field | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `head_index` | `"descending"` / `"ascending"` | `"descending"` | descending/ascending declares head ordering; the current real graph only records it without changing traversal. |

### Execution Rules and Combination Constraints

Maintains removed edges, comparing current loss with loss after removing each candidate. Candidate order matters; this is not a one-shot independent-edge ranking. Temporary TransformerLens hook configuration is restored afterward.

scorer Asset (objective:scorer only): `{kind: target_logit, target_field: target_id}` reads an integer vocabulary ID from the record, or encodes a unique token when target_encoding:single_token_text. `{kind:logit_difference,correct_field:correct_id,incorrect_field:incorrect_id}` reads two integer IDs. Actual losses are negative logit/negative logit difference.

positions:shared shares each edge across tokens; all_valid expands positions and requires equal clean lengths. features:individual expands residual dimensions and may create huge graphs. Default repository traversal is fixed and unaffected by parent_order.

### Source Locations

[src/mi/operators/circuits/acdc/operator.py](../../../src/mi/operators/circuits/acdc/operator.py); [src/mi/operators/circuits/acdc/params.py](../../../src/mi/operators/circuits/acdc/params.py); [src/mi/operators/circuits/acdc/spec.py](../../../src/mi/operators/circuits/acdc/spec.py).
