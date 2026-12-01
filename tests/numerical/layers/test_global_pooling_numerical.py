import numpy as np
import pytest

from depthtensor import Tensor
from depthml.layers.global_pooling import GlobalAveragePooling2D

def test_forward_pass_math():
    layer = GlobalAveragePooling2D()

    data = np.array(
        [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]], dtype=np.float32
    )

    x = Tensor(data, requires_grad=True, device="cpu")
    out = layer(x)

    # One mean per channel.
    expected_out = np.array([[2.5, 6.5]], dtype=np.float32)

    np.testing.assert_allclose(out.data, expected_out)

    assert out.shape == (1, 2)

def test_backward_pass_math():
    layer = GlobalAveragePooling2D()
    data = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32)
    x = Tensor(data, requires_grad=True, device="cpu")

    out = layer(x)

    out.backward(np.ones_like(out.data))

    # Each input gets one quarter of the gradient.
    expected_dx = np.full((1, 1, 2, 2), 0.25, dtype=np.float32)

    np.testing.assert_allclose(x.grad, expected_dx)

@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_large_finite_values_keep_a_finite_mean(dtype, device):
    xp = np if device == "cpu" else pytest.importorskip("cupy")
    if device == "cuda" and not xp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    largest = xp.finfo(dtype).max
    data = xp.full((1, 1, 1, 2), largest, dtype=dtype)
    x = Tensor(data, device=device, requires_grad=True)
    with np.errstate(over="raise"):
        out = GlobalAveragePooling2D()(x)
        out.backward()

    assert out.dtype == data.dtype
    xp.testing.assert_array_equal(out.data, [[largest]])
    xp.testing.assert_array_equal(x.grad, [[[[0.5, 0.5]]]])
