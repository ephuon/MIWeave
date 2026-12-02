# `compare_direction_geometry`

[English](compare_direction_geometry.md) | [中文](compare_direction_geometry_ZH.md)

Compare direction angles, projections, and orthogonal residuals at specified layers.

## Minimal Usage

left/right are direction sets with layer/values; requested layers must exist and vectors must be finite, nonzero, and equally sized. Supplied model fingerprints must agree.

**Current limitation:** l2_distance compares unit vectors, so original magnitude differences do not increase it. See the [summary](../current_limitations.md) for other confirmed limitations.

Registered backends: `toy`, `transformers`. Real models must also satisfy this page's data, coordinate, and capability requirements; toy is only for workflow checks.

This step fragment can replace the corresponding step in the [complete example configuration](../../../reproduce/harmfulness_refusal_separation/harmfulness_refusal_separation.yaml). Resource names, upstream steps, and layer indices come from that configuration; adapt them using this page's rules. Static validation checks declarations, not whether every runtime connection is implemented.

<!-- operator-example -->
```yaml
- id: compare_directions
  operator: compare_direction_geometry
  inputs:
    left: $steps.fit_harmfulness.centroids
    right: $steps.fit_refusal.centroids
  params:
    layer_pairs:
    - - 20
      - 20
    measures:
    - cosine
    - absolute_cosine
    - left_on_right
    - right_on_left
    - orthogonal_residual_fraction
```

## Inputs and Outputs

| Input port | Accepted type | Required | How to specify |
|---|---|---|---|
| `left` | `ContrastiveCentroidDirectionSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |
| `right` | `ContrastiveCentroidDirectionSet` | Yes | `$steps.<id>.<output_port>`; check actual payload requirements below. |

| Output port | Declared type | Always produced? |
|---|---|---|
| `geometry` | `DirectionGeometryTable` | Yes; see task-specific differences below |

geometry is DirectionGeometryTable with left_layer, right_layer, requested metrics, and provenance fingerprints.

Output references use `$steps.<id>.<port>`. Reference only ports actually produced by the current task or option.

## Model Effects

Processes existing data/artifacts without updating language-model weights.

## Common Parameters

This table lists every top-level parameter. Defaults are declared values; actual `null` fallbacks, aliases, mutually exclusive combinations, and unimplemented behavior appear in the effects column. Omission and explicit `null` are not always equivalent; unknown fields raise errors.

| Parameter | Type and allowed values | Required / default | Effect |
|---|---|---|---|
| `layer_pairs` | list[list[integer; ≥0]] | Required | Nonempty distinct [left layer,right layer] pairs, e.g. [[0,0],[1,2]]. |
| `measures` | list[`"cosine"` / `"absolute_cosine"` / `"angle_degrees"` / `"l2_distance"` / `"left_on_right"` / `"right_on_left"` / `"orthogonal_residual_fraction"`] | Required | cosine is signed angle cosine; absolute_cosine its magnitude; angle_degrees=acos(cosine) in degrees; l2_distance is unit-vector distance; left_on_right=(a·b)/\|\|b\|\|²; right_on_left=(a·b)/\|\|a\|\|²; orthogonal_residual_fraction=sqrt(1−cos²). List must be nonempty and unique. |

## Advanced Usage (Usually Not Needed)

### Execution Rules and Combination Constraints

Computes requested geometry per layer pair without automatically aligning different models' coordinate systems.

### Source Locations

[src/mi/operators/evaluation/compare_direction_geometry/operator.py](../../../src/mi/operators/evaluation/compare_direction_geometry/operator.py); [src/mi/operators/evaluation/compare_direction_geometry/params.py](../../../src/mi/operators/evaluation/compare_direction_geometry/params.py); [src/mi/operators/evaluation/compare_direction_geometry/spec.py](../../../src/mi/operators/evaluation/compare_direction_geometry/spec.py).
