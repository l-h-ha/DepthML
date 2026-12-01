from unittest.mock import MagicMock, patch
from depthtensor import Tensor
from depthml.layers.conv2d import Conv2d

def test_conv2d_compute_output_shape():
    layer = Conv2d(filters=16, kernel_size=3, stride=2, padding=1)

    # Input shape: (C, H, W)
    in_shape = (3, 32, 32)
    out_shape = layer.compute_output_shape(in_shape)

    # H_out = (32 - 3 + 2(1)) // 2 + 1 = 31 // 2 + 1 = 15 + 1 = 16
    assert out_shape == (16, 16, 16)

def test_conv2d_build():
    layer = Conv2d(filters=32, kernel_size=3, padding=1)

    assert not hasattr(layer, "built") or not layer.built

    # Input shape: (C, H, W)
    layer.build(input_shape=(3, 64, 64), device="cpu")

    assert layer.built is True

    # w_shape = (filters, in_channels, kH, kW)
    assert layer.w.shape == (32, 3, 3, 3)
    assert layer.b.shape == (32,)

    assert layer.w.requires_grad is True
    assert layer.b.requires_grad is True

def test_conv2d_call_delegation():
    layer = Conv2d(filters=8, kernel_size=3, stride=2, padding=1)
    layer.w = MagicMock(spec=Tensor)
    layer.b = MagicMock(spec=Tensor)

    mock_x = MagicMock(spec=Tensor)

    with patch("depthml.layers.conv2d.func") as mock_func:
        mock_output = MagicMock(spec=Tensor)
        mock_func.return_value = mock_output

        result = layer(mock_x)

        mock_func.assert_called_once_with(mock_x, layer.w, layer.b, stride=2, padding=1)
        assert result == mock_output
