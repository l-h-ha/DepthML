import numpy as np

from depthtensor import float16, float32
from depthml.initializers.glorot import GlorotUniform, GlorotNormal

_atol = 1e-2

class TestGlorotUniformNumerical:
    def test_statistical_properties(self):
        initializer = GlorotUniform()
        shape = (1000, 1000)  # Large shape for stable statistics (1M elements)

        tensor = initializer(shape, device="cpu", requires_grad=False, dtype=float32)
        data = tensor.data  # Assuming Tensor.data returns the underlying numpy array

        # Calculate theoretical values assuming compute_fans returns (1000, 1000)
        fan_in, fan_out = 1000, 1000
        expected_limit = np.sqrt(6.0 / (fan_in + fan_out))
        expected_variance = 2.0 / (
            fan_in + fan_out
        )  # var of uniform is limit^2 / 3

        # 1. Check bounds
        assert np.max(data) <= expected_limit
        assert np.min(data) >= -expected_limit

        # The actual max/min should be very close to the limits in a sample of 1M
        np.testing.assert_allclose(np.max(data), expected_limit, atol=_atol)
        np.testing.assert_allclose(np.min(data), -expected_limit, atol=_atol)

        # Check mean
        np.testing.assert_allclose(np.mean(data), 0.0, atol=_atol)

        # Check var
        np.testing.assert_allclose(np.var(data), expected_variance, atol=_atol)

class TestGlorotNormalNumerical:
    def test_statistical_properties(self):
        initializer = GlorotNormal()
        shape = (1000, 1000)

        tensor = initializer(shape, device="cpu", requires_grad=False, dtype=float32)
        data = tensor.data

        fan_in, fan_out = 1000, 1000
        expected_std = np.sqrt(2.0 / (fan_in + fan_out))
        expected_variance = 2.0 / (fan_in + fan_out)

        # Check mean
        np.testing.assert_allclose(np.mean(data), 0.0, atol=_atol)

        # Check var
        np.testing.assert_allclose(np.var(data), expected_variance, atol=_atol)

        # Check stddev
        np.testing.assert_allclose(np.std(data), expected_std, atol=_atol)

    def test_float16_weights_are_leaves(self):
        initializer = GlorotNormal()
        tensor = initializer((32, 16), device="cpu", requires_grad=True, dtype=float16)

        assert tensor.dtype == float16
        assert tensor.requires_grad
        assert not tensor.prev
        assert tensor.grad_fn is None
