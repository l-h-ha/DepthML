import numpy as np
import pytest

from depthtensor import Tensor
from depthml.layers.dropout import Dropout

def test_dropout_training_false():
    layer = Dropout(rate=0.5, training=False)
    data = np.ones((10, 10), dtype=np.float32)
    x = Tensor(data, requires_grad=True, device="cpu")

    out = layer(x)

    np.testing.assert_allclose(out.data, data)
    assert out is x

def test_dropout_rate_zero():
    layer = Dropout(rate=0.0, training=True)
    data = np.ones((10, 10), dtype=np.float32)
    x = Tensor(data, requires_grad=True, device="cpu")

    out = layer(x)

    np.testing.assert_allclose(out.data, data)
    assert out is x

def test_dropout_scaling_and_masking():
    rate = 0.5
    layer = Dropout(rate=rate, training=True)

    # Large tensor for stable statistical properties
    data = np.ones((1000, 1000), dtype=np.float32)
    x = Tensor(data, requires_grad=True, device="cpu")

    out = layer(x)
    out_data = out.data

    # Inverted dropout scales active neurons by 1 / (1 - rate)
    expected_scale = 1.0 / (1.0 - rate)

    unique_vals = np.unique(out_data)

    assert len(unique_vals) <= 2

    for val in unique_vals:
        assert np.isclose(val, 0.0) or np.isclose(val, expected_scale)

    # Check if ~50% of elements were dropped
    actual_drop_rate = np.mean(out_data == 0.0)

    assert 0.45 < actual_drop_rate < 0.55

def test_dropout_rate_one_zeros_inputs_and_gradients():
    x = Tensor(np.array(np.inf, dtype=np.float32), requires_grad=True)
    out = Dropout(rate=1.0)(x)
    out.backward()

    assert out.shape == x.shape
    assert out.item() == 0.0
    assert x.grad.item() == 0.0

@pytest.mark.parametrize("rate", [0.5, 0.99999])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dropout_masks_nonfinite_values_and_keeps_float16(rate, device, monkeypatch):
    xp = np if device == "cpu" else pytest.importorskip("cupy")
    if device == "cuda" and not xp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    sample = xp.array([0.0, 0.0, 0.999999])
    monkeypatch.setattr(xp.random, "random", lambda shape: sample)
    value = 2**-10
    data = xp.array([xp.inf, xp.nan, value], dtype=xp.float16)
    seed = xp.array([xp.nan, xp.inf, value], dtype=xp.float16)
    x = Tensor(data, device=device, requires_grad=True)
    out = Dropout(rate=rate)(x)
    out.backward(seed)

    expected = xp.array([0.0, 0.0, value / (1 - rate)], dtype=xp.float16)

    assert out.dtype == data.dtype
    xp.testing.assert_array_equal(out.data, expected)
    xp.testing.assert_array_equal(x.grad, expected)
