import numpy as np
import pytest
from depthtensor import Tensor

from depthml.layers.embedding import Embedding
from depthml.layers.layer_norm import LayerNorm
from depthml.optimizers import SGD
from depthml.utils import get_xp

@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA unavailable.")

    return request.param

@pytest.mark.parametrize("padding_idx", [None, -1])
def test_embedding_backward_and_state(device, padding_idx):
    layer = Embedding(4, 2, padding_idx=padding_idx)
    layer.build((3,), device)
    xp = get_xp(layer.weight.data)
    if padding_idx is not None:
        xp.testing.assert_array_equal(layer.weight.data[-1], [0, 0])

    weight = np.arange(8, dtype=np.float32).reshape(4, 2)
    layer.load_state_dict({"weight": weight})
    indices = np.array([[2, 0], [1, 3], [2, 1]]).T
    x = Tensor(xp.asarray(indices.T).T, device=device)
    y = layer(x)

    assert y.shape[1:] == layer.compute_output_shape(x.shape[1:])
    assert y.device == device
    xp.testing.assert_array_equal(y.data, weight[indices])

    grad = np.arange(1, 13, dtype=np.float32).reshape(y.shape)
    y.backward(xp.asarray(grad))
    expected = np.zeros_like(weight)
    np.add.at(expected, indices, grad)
    if padding_idx is not None:
        expected[-1] = 0

    xp.testing.assert_array_equal(layer.weight.grad, expected)
    SGD(layer.parameters(), learning_rate=0.25).step()

    np.testing.assert_array_equal(layer.state_dict()["weight"], weight - 0.25 * expected)

def test_embedding_index_shapes_and_bounds(device):
    layer = Embedding(4, 2)
    layer.build((), device)
    x = Tensor(1, device=device, dtype=np.int32)

    assert layer(x).shape == (2,)
    assert layer(Tensor(np.empty((2, 0), dtype=np.int32), device=device)).shape == (2, 0, 2)

    for index in (-1, 4, np.uint64(2**64 - 1)):
        with pytest.raises(IndexError, match="Embedding index"):
            layer(Tensor(index, device=device))

    for value in (1.0, True):
        with pytest.raises(TypeError, match="indices must be integers"):
            layer(Tensor(value, device=device))

@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_layer_norm_forward_and_backward(device, dtype):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(4, 3, 2)).astype(dtype)
    x = Tensor(values, device=device, requires_grad=True).transpose((0, 2, 1))
    layer = LayerNorm((2, 3))
    layer.build(x.shape[1:], device)

    assert set(layer.state_dict()) == {"weight", "bias"}

    weight = rng.normal(size=(2, 3)).astype(np.float32)
    bias = rng.normal(size=(2, 3)).astype(np.float32)
    layer.load_state_dict({"weight": weight, "bias": bias})
    xp = get_xp(x.data)
    y = layer(x)

    assert y.dtype == x.dtype
    assert y.device == device

    values = values.transpose((0, 2, 1)).astype(np.float64)
    axes = (1, 2)
    centered = values - values.mean(axis=axes, keepdims=True)
    inv_std = 1 / np.sqrt(values.var(axis=axes, keepdims=True) + layer.eps)
    normalized = centered * inv_std
    rtol = atol = 2e-3 if dtype == np.float16 else 2e-6

    xp.testing.assert_allclose(y.data, normalized * weight + bias, rtol=rtol, atol=atol)

    grad = rng.normal(size=y.shape).astype(dtype)
    y.backward(xp.asarray(grad))
    dx = grad.astype(np.float64) * weight
    dx = inv_std * (
        dx - dx.mean(axis=axes, keepdims=True)
        - normalized * (dx * normalized).mean(axis=axes, keepdims=True)
    )

    xp.testing.assert_allclose(x.grad, dx, rtol=rtol, atol=atol)
    xp.testing.assert_allclose(layer.weight.grad, (normalized * grad).sum(axis=0), atol=atol)
    xp.testing.assert_allclose(layer.bias.grad, grad.astype(np.float64).sum(axis=0), atol=atol)

@pytest.mark.parametrize("affine, names", [(True, {"weight"}), (False, set())])
def test_layer_norm_options_and_shape(device, affine, names):
    layer = LayerNorm(3, bias=False, elementwise_affine=affine)

    assert layer.compute_output_shape((2, 3)) == (2, 3)
    layer.build((3,), device)

    assert set(layer.state_dict()) == names

    x = Tensor([[1.0, 2.0, 4.0]], device=device)
    xp = get_xp(x.data)
    y = layer(x)
    layer.training = False

    xp.testing.assert_array_equal(layer(x).data, y.data)

    with pytest.raises(ValueError, match="normalized_shape"):
        layer(Tensor([[1.0, 2.0]], device=device))

    with pytest.raises(TypeError, match="floating-point"):
        layer(Tensor([[1, 2, 4]], device=device))
