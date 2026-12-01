import numpy as np
import pytest

from depthtensor import Tensor
from depthml.layers.batch_normalization import BatchNormalization

def test_batch_norm_forward_training():
    # Zero momentum uses the current batch stats.
    layer = BatchNormalization(axis=-1, momentum=0.0, epsilon=1e-5, training=True)
    layer.build(input_shape=(3,), device="cpu")

    data = np.array(
        [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0], [7.0, 8.0, 9.0]],
        dtype=np.float32,
    )
    x = Tensor(data, requires_grad=True, device="cpu")

    out = layer(x)

    out_mean = np.mean(out.data, axis=0)
    out_var = np.var(out.data, axis=0)

    np.testing.assert_allclose(out_mean, 0.0, atol=1e-5)
    np.testing.assert_allclose(out_var, 1.0, atol=1e-4)

def test_batch_norm_moving_averages_update():
    layer = BatchNormalization(axis=-1, momentum=0.9, training=True)
    layer.build(input_shape=(2,), device="cpu")

    np.testing.assert_allclose(layer.moving_mean.data, 0.0)
    np.testing.assert_allclose(layer.moving_variance.data, 1.0)

    data = np.array([[8.0, 18.0], [12.0, 22.0]], dtype=np.float32)
    x = Tensor(data, requires_grad=False, device="cpu")

    layer(x)

    # Expected moving mean = 0.9 * 0 + 0.1 * [10, 20] = [1, 2]
    np.testing.assert_allclose(layer.moving_mean.data, np.array([1.0, 2.0]), atol=1e-5)

    # Each column has a sample variance of 8, so the running variance is 0.9 + 0.1*8.
    np.testing.assert_allclose(
        layer.moving_variance.data, np.array([1.7, 1.7]), atol=1e-5
    )

def test_batch_norm_forward_inference():
    layer = BatchNormalization(axis=-1, epsilon=1e-5, training=False)
    layer.build(input_shape=(2,), device="cpu")

    layer.moving_mean.data = np.array([1.0, -1.0], dtype=np.float32)
    layer.moving_variance.data = np.array(
        [4.0, 9.0], dtype=np.float32
    )  # stddevs are 2.0 and 3.0

    data = np.array([[3.0, 5.0], [-1.0, -7.0]], dtype=np.float32)
    x = Tensor(data, requires_grad=False, device="cpu")

    out = layer(x)

    # Subtract the stored means and divide by the stored standard deviations.
    expected = np.array([[1.0, 2.0], [-1.0, -2.0]], dtype=np.float32)

    np.testing.assert_allclose(out.data, expected, atol=1e-4)

def test_batch_norm_training_gradients():
    layer = BatchNormalization(axis=1)
    layer.build((2, 3), device="cpu")
    data = np.arange(12, dtype=np.float64).reshape(2, 2, 3)
    x = Tensor(data, requires_grad=True)
    seed = np.square(data)
    axes = (0, 2)

    out = layer(x)
    out.backward(seed)

    inv_std = 1 / np.sqrt(data.var(axis=axes, keepdims=True) + layer.epsilon)
    norm = (data - data.mean(axis=axes, keepdims=True)) * inv_std
    expected_dx = inv_std * (
        seed - seed.mean(axis=axes, keepdims=True)
        - norm * (seed * norm).mean(axis=axes, keepdims=True)
    )

    np.testing.assert_allclose(x.grad, expected_dx, atol=1e-10)
    np.testing.assert_allclose(layer.gamma.grad, (seed * norm).sum(axis=axes), rtol=1e-6)
    np.testing.assert_allclose(layer.beta.grad, seed.sum(axis=axes))

@pytest.fixture(params=("cpu", "cuda"))
def device_xp(request):
    device = request.param
    xp = np if device == "cpu" else pytest.importorskip("cupy")
    if device == "cuda" and not xp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    return device, xp

@pytest.mark.parametrize("dtype, value", [(np.float32, 3e38), (np.float64, np.finfo(np.float64).max)])
def test_batch_norm_large_constant_features(dtype, value, device_xp):
    device, xp = device_xp
    layer = BatchNormalization(momentum=0.0)
    layer.build((1,), device=device)
    x = Tensor(xp.full((3, 1), value, dtype=dtype), device=device, requires_grad=True)

    out = layer(x)
    seed = xp.arange(3, dtype=dtype).reshape(3, 1)
    out.backward(seed)

    assert layer.moving_mean.dtype == dtype
    xp.testing.assert_array_equal(layer.moving_mean.data, x.data[0])
    xp.testing.assert_array_equal(layer.moving_variance.data, [0])
    xp.testing.assert_array_equal(out.data, xp.zeros_like(x.data))
    xp.testing.assert_allclose(x.grad, (seed - 1) / np.sqrt(layer.epsilon), rtol=1e-7)

    layer.training = False

    xp.testing.assert_array_equal(layer(x).data, xp.zeros_like(x.data))

def test_batch_norm_large_representable_variance(device_xp):
    device, xp = device_xp
    layer = BatchNormalization(momentum=0.0)
    layer.build((1,), device=device)
    data = xp.array([[-1e154], [1e154], [-1e154], [1e154]])
    x = Tensor(data, device=device, requires_grad=True)

    out = layer(x)
    out.backward(xp.array([[0.0], [0.0], [2.0], [2.0]]))

    xp.testing.assert_allclose(out.data, xp.sign(data), rtol=1e-14)
    xp.testing.assert_allclose(layer.moving_variance.data, [1e308 * (4 / 3)], rtol=1e-14)
    expected_grad = xp.array([[-1e-154], [-1e-154], [1e-154], [1e-154]])

    xp.testing.assert_allclose(x.grad, expected_grad, rtol=1e-14, atol=0)

    layer.training = False

    xp.testing.assert_allclose(layer(x).data, xp.sign(data) * np.sqrt(3 / 4), rtol=1e-14)
