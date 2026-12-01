import numpy as np
import pytest

from depthtensor import Tensor
from depthml.layers.conv2d import Conv2DFunc

def test_conv2d_forward_math():
    conv_func = Conv2DFunc()

    x_data = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
    x = Tensor(x_data, requires_grad=True, device="cpu")

    w_data = np.ones((1, 1, 2, 2), dtype=np.float32)
    w = Tensor(w_data, requires_grad=True, device="cpu")

    b_data = np.array([1.0], dtype=np.float32)
    b = Tensor(b_data, requires_grad=True, device="cpu")

    out = conv_func(x, w, b, stride=1, padding=0)

    # Each output is a 2x2 patch sum plus the bias.
    expected_out = np.array([[[[13.0, 17.0], [25.0, 29.0]]]], dtype=np.float32)

    assert out.shape == (1, 1, 2, 2)
    np.testing.assert_allclose(out.data, expected_out)

def test_conv2d_backward_math():
    conv_func = Conv2DFunc()

    x_data = np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3)
    w_data = np.ones((1, 1, 2, 2), dtype=np.float32)
    b_data = np.array([1.0], dtype=np.float32)

    x = Tensor(x_data, requires_grad=True, device="cpu")
    w = Tensor(w_data, requires_grad=True, device="cpu")
    b = Tensor(b_data, requires_grad=True, device="cpu")

    out = conv_func(x, w, b)

    out.backward(np.ones_like(out.data))

    # Each of the four outputs contributes one to the bias gradient.
    np.testing.assert_allclose(b.grad, np.array([4.0]))

    # Sum input patches at each filter position.
    expected_dw = np.array([[[[12.0, 16.0], [24.0, 28.0]]]], dtype=np.float32)

    np.testing.assert_allclose(w.grad, expected_dw)

    # The input gradient counts the patches that cover each pixel.
    expected_dx = np.array(
        [[[[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]]], dtype=np.float32
    )

    np.testing.assert_allclose(x.grad, expected_dx)

    out.backward(np.full(out.shape, 2, dtype=np.float32))

    np.testing.assert_allclose(b.grad, np.array([12.0]))
    np.testing.assert_allclose(w.grad, 3 * expected_dw)
    np.testing.assert_allclose(x.grad, 3 * expected_dx)

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_conv2d_uses_the_bias_dtype(device):
    xp = np if device == "cpu" else pytest.importorskip("cupy")
    if device == "cuda" and not xp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    values = xp.ones((1, 1, 1, 1), dtype=xp.float16)
    x = Tensor(values.copy(), device=device, requires_grad=True)
    w = Tensor(values.copy(), device=device, requires_grad=True)
    b = Tensor(xp.array([100000], dtype=xp.float32), device=device, requires_grad=True)

    with np.errstate(over="raise"):
        out = Conv2DFunc()(x, w, b)
        out.backward()

    assert out.dtype == xp.float32
    xp.testing.assert_array_equal(out.data, [[[[100001]]]])
    xp.testing.assert_array_equal(x.grad, [[[[1]]]])
    xp.testing.assert_array_equal(w.grad, [[[[1]]]])
    xp.testing.assert_array_equal(b.grad, [1])
