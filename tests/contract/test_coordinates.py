import pytest

from mi.models.coordinates import (
    ModelComponent,
    ModelCoordinate,
    ModelParameterComponent,
    ParameterCoordinate,
    repository_depth_to_coordinate,
)


def test_embedding_is_not_block_zero() -> None:
    assert repository_depth_to_coordinate(0) == ModelCoordinate(ModelComponent.EMBEDDING_OUTPUT)
    assert repository_depth_to_coordinate(1) == ModelCoordinate(ModelComponent.LAYER_OUTPUT, 0)


def test_block_zero_is_first_transformer_block() -> None:
    assert ModelCoordinate(ModelComponent.LAYER_INPUT, 0).layer == 0


def test_public_parameter_coordinate_round_trips() -> None:
    coordinate = ParameterCoordinate(ModelParameterComponent.MLP_OUTPUT_PROJECTION, layer=1)
    assert ParameterCoordinate.from_value(coordinate.to_dict()) == coordinate


def test_graph_coordinate_fields_require_a_block_layer() -> None:
    with pytest.raises(ValueError, match="head or port"):
        ModelCoordinate(ModelComponent.EMBEDDING_OUTPUT, head=0)


@pytest.mark.parametrize(
    "coordinate",
    [
        ModelCoordinate(ModelComponent.TOKEN_EMBEDDING_OUTPUT),
        ModelCoordinate(ModelComponent.POSITION_EMBEDDING_OUTPUT),
        ModelCoordinate(ModelComponent.ATTENTION_INPUT, 1, head=0, port="q", position=2),
        ModelCoordinate(ModelComponent.ATTENTION_INPUT, 1, port="combined"),
        ModelCoordinate(ModelComponent.ATTENTION_HEAD_RESULT, 1, head=0),
        ModelCoordinate(ModelComponent.MLP_INPUT, 1, feature=3),
        ModelCoordinate(ModelComponent.MODEL_OUTPUT),
    ],
)
def test_public_graph_coordinates_round_trip(coordinate: ModelCoordinate) -> None:
    assert ModelCoordinate.from_value(coordinate.to_dict()) == coordinate


def test_attention_port_is_rejected_on_other_components() -> None:
    with pytest.raises(ValueError, match="port is only valid"):
        ModelCoordinate(ModelComponent.MLP_INPUT, 0, port="q")
