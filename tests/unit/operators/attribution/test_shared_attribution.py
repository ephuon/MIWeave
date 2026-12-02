from mi.operators import params
from mi.operators.attribution import _shared
from mi.operators.attribution.attribute_select_units import operator as fused
from mi.operators.attribution.attribute_select_units.params import AttributeSelectUnitsParams
from mi.operators.attribution.attribute_units import operator as dense
from mi.operators.attribution.attribute_units.params import AttributeUnitsParams
from mi.operators.attribution.causal_tracing import operator as tracing
from mi.operators.attribution.causal_tracing.params import CausalTracingNoiseParams
from mi.operators.shared import capture


def test_attribution_shared_helpers_and_nested_parameters_are_unique():
    assert dense._attribute_record_layer_scores is fused._attribute_record_layer_scores
    assert dense._attribute_record_layer_scores is _shared._attribute_record_layer_scores
    assert AttributeSelectUnitsParams.__bases__ == (AttributeUnitsParams,)
    assert params.CausalTracingNoiseParams is CausalTracingNoiseParams
    for name in ["_continuation_ids", "_subject_position", "_capture"]:
        assert (
            getattr(tracing, name)
            is tracing.causal_tracing_run.__globals__[name]
            is getattr(capture, name)
        )
