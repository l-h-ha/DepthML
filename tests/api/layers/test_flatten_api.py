import pytest

from unittest.mock import MagicMock, patch
from depthtensor import Tensor
from depthml.layers.flatten import Flatten

def test_compute_output_shape():
    layer = Flatten()

    # Input shape typically passed as (C, H, W) without batch dimension
    in_shape = (3, 32, 32)
    out_shape = layer.compute_output_shape(in_shape)

    # 3 * 32 * 32 = 3072
    assert out_shape == (3072,)

def test_build_method():
    layer = Flatten()

    # build is a pass-through, just verify it runs without error
    try:
        layer.build(input_shape=(3, 32, 32), device="cpu")
    except Exception as e:
        pytest.fail(f"build method raised an exception: {e}")

def test_call_delegates_to_flatten_op():
    layer = Flatten()
    mock_input = MagicMock(spec=Tensor)

    # Patch the instantiated flatten_op directly in the module namespace
    with patch("depthml.layers.flatten.flatten_op") as mock_flatten_op:
        mock_tensor = MagicMock(spec=Tensor)
        mock_flatten_op.return_value = mock_tensor

        result = layer(mock_input)

        # Verify the layer calls flatten_op with X
        mock_flatten_op.assert_called_once_with(mock_input)
        assert result == mock_tensor

def test_name_property():
    layer = Flatten(name="custom_flatten")

    assert layer.name == "custom_flatten"
