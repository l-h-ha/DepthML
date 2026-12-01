import numpy as np

from depthtensor import float16, float32
from depthml.initializers.kaiming import KaimingUniform, KaimingNormal

_atol = 1e-2

class TestKaimingUniformNumerical:
    def test_statistical_properties_fan_in(self):
        # Default is a=0, mode="fan_in"
        initializer = KaimingUniform()
        shape = (1000, 1000)  # 1M elements for stable statistics

        tensor = initializer(shape, device="cpu", requires_grad=False, dtype=float32)
        data = tensor.data

        fan_in = 1000
        gain = np.sqrt(2.0)  # a=0 -> sqrt(2 / 1)
        expected_std = gain / np.sqrt(fan_in)
        expected_limit = np.sqrt(3.0) * expected_std
        expected_variance = expected_limit**2 / 3.0  # var of uniform is limit^2 / 3

        # assert bounds
        assert np.max(data) <= expected_limit
        assert np.min(data) >= -expected_limit

        # The actual max/min should be very close to the limits in a sample of 1M
        np.testing.assert_allclose(np.max(data), expected_limit, atol=_atol)
        np.testing.assert_allclose(np.min(data), -expected_limit, atol=_atol)

        # assert mean
        np.testing.assert_allclose(np.mean(data), 0.0, atol=_atol)

        # assert var
        np.testing.assert_allclose(np.var(data), expected_variance, atol=_atol)

class TestKaimingNormalNumerical:
    def test_statistical_properties_fan_out(self):
        # Test with fan_out and a leaky relu 'a' parameter for variety
        a_val = 0.2  # Typical LeakyReLU negative slope
        initializer = KaimingNormal(a=a_val, mode="fan_out")
        shape = (1000, 1000)

        tensor = initializer(shape, device="cpu", requires_grad=False, dtype=float32)
        data = tensor.data

        fan_out = 1000
        gain = np.sqrt(2.0 / (1 + a_val**2))
        expected_std = gain / np.sqrt(fan_out)
        expected_variance = expected_std**2

        # assert mean
        np.testing.assert_allclose(np.mean(data), 0.0, atol=_atol)

        # assert var
        np.testing.assert_allclose(np.var(data), expected_variance, atol=_atol)

        # assert stddev
        np.testing.assert_allclose(np.std(data), expected_std, atol=_atol)

    def test_float16_weights_are_leaves(self):
        initializer = KaimingNormal()
        tensor = initializer((32, 16), device="cpu", requires_grad=True, dtype=float16)

        assert tensor.dtype == float16
        assert tensor.requires_grad
        assert not tensor.prev
        assert tensor.grad_fn is None
