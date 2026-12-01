import numpy as np
import pytest

from depthtensor import Tensor
from depthml.activations import ELU, GELU, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh

def test_relu_backward():
    x = Tensor(np.array([-1.0, 0.0, 1.0, 2.0]), requires_grad=True)
    y = ReLU()(x)
    y.backward()

    np.testing.assert_array_equal(y.data, [0.0, 0.0, 1.0, 2.0])
    np.testing.assert_array_equal(x.grad, [0.0, 0.0, 1.0, 1.0])

def test_relu_no_grad():
    y = ReLU()(Tensor(np.array([-1.0, 0.0, 1.0])))

    assert not y.requires_grad

def test_leaky_relu_forward_backward():
    x = Tensor(np.array([-1.0, 0.0, 1.0, 2.0]), requires_grad=True)
    y = LeakyReLU(alpha=2.0)(x)
    y.backward()

    np.testing.assert_array_equal(y.data, [-2.0, 0.0, 1.0, 2.0])
    np.testing.assert_array_equal(x.grad, [2.0, 2.0, 1.0, 1.0])

def test_elu_forward_backward():
    x = Tensor(np.array([-1000.0, -1e-12, 0.0, 1.0, 1000.0]), requires_grad=True)

    with np.errstate(over="raise"):
        y = ELU(alpha=0.5)(x)
        y.backward()

    np.testing.assert_allclose(y.data, [-0.5, 0.5 * np.expm1(-1e-12), 0.0, 1.0, 1000.0])
    np.testing.assert_allclose(x.grad, [0.0, 0.5 * np.exp(-1e-12), 0.5, 1.0, 1.0])

@pytest.mark.parametrize(
    ("activation", "values", "gradient"),
    [
        (Sigmoid(), [0.0, 0.5, 1.0], [0.0, 0.25, 0.0]),
        (Tanh(), [-1.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        (GELU(), [0.0, 0.0, 1e200], [0.0, 0.5, 1.0]),
    ],
)
def test_activation_large_inputs(activation, values, gradient):
    x = Tensor(np.array([-1e200, 0.0, 1e200]), requires_grad=True)
    with np.errstate(over="raise", invalid="raise"):
        y = activation(x)
        y.backward()

    np.testing.assert_allclose(y.data, values)
    np.testing.assert_allclose(x.grad, gradient)

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_gelu_at_infinity(device):
    xp = np if device == "cpu" else pytest.importorskip("cupy")
    if device == "cuda" and not xp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    values = xp.array([-xp.inf, 0, xp.inf], dtype=xp.float32)
    x = Tensor(values, device=device, requires_grad=True)
    with np.errstate(invalid="raise"):
        y = GELU()(x)
        y.backward()

    xp.testing.assert_array_equal(y.data, [0.0, 0.0, xp.inf])
    xp.testing.assert_array_equal(x.grad, [0.0, 0.5, 1.0])

def test_softmax_axis_forward_backward():
    x = Tensor(np.array([[1000.0, -1000.0], [1000.0, -1000.0]]), requires_grad=True)
    y = Softmax(axis=0)(x)
    y.backward(np.array([[1.0, 0.0], [0.0, 2.0]]))

    np.testing.assert_allclose(y.data, np.full((2, 2), 0.5))
    np.testing.assert_allclose(x.grad, [[0.25, -0.5], [-0.25, 0.5]])

def test_softmax_float16_many_classes():
    x = Tensor(np.zeros(65536, dtype=np.float16), requires_grad=True)
    y = Softmax()(x)

    assert y.dtype == x.dtype
    np.testing.assert_allclose(y.data, 1.0 / x.size)
