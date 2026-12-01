from unittest.mock import MagicMock, patch
from depthtensor import Tensor
from depthml.layers.pooling import MaxPooling2D

def test_compute_output_shape():
    layer = MaxPooling2D(kernel_size=2, stride=2, padding=0)

    # Input shape typically passed as (C, H, W)
    in_shape = (3, 32, 32)
    out_shape = layer.compute_output_shape(in_shape)

    # (32 - 2 + 0) // 2 + 1 = 16
    assert out_shape == (3, 16, 16)

def test_compute_output_shape_with_padding():
    # If stride is None, it defaults to kernel_size (3)
    layer = MaxPooling2D(kernel_size=3, padding=1)

    in_shape = (1, 5, 5)
    out_shape = layer.compute_output_shape(in_shape)

    # (5 - 3 + 2(1)) // 3 + 1 = 4 // 3 + 1 = 1 + 1 = 2
    assert out_shape == (1, 2, 2)

def test_build_method():
    layer = MaxPooling2D()

    assert not hasattr(layer, "built") or not layer.built

    layer.build(input_shape=(3, 32, 32), device="cpu")

    assert layer.built is True

def test_call_delegates_to_pool_op():
    layer = MaxPooling2D(kernel_size=2, stride=2, padding=1)
    mock_input = MagicMock(spec=Tensor)

    # Patch the instantiated pool_op directly in the module namespace
    with patch("depthml.layers.pooling.pool_op") as mock_pool_op:
        mock_tensor = MagicMock(spec=Tensor)
        mock_pool_op.return_value = mock_tensor

        result = layer(mock_input)

        # Verify the layer calls pool_op with its initialized parameters
        mock_pool_op.assert_called_once_with(
            mock_input, layer.kernel_size, layer.stride, layer.padding
        )

        assert result == mock_tensor
