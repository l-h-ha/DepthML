import numpy as np

from depthtensor import float32
from depthml.initializers.ones import Ones

_atol = 1e-7

class TestOnesNumerical:
    def test_statistical_properties(self):
        initializer = Ones()
        shape = (500, 500)

        tensor = initializer(shape, device="cpu", requires_grad=False, dtype=float32)
        data = tensor.data

        assert np.all(data == 1.0), "Not all elements are 1.0"
        np.testing.assert_allclose(np.mean(data), 1.0, atol=_atol)
        np.testing.assert_allclose(np.var(data), 0.0, atol=_atol)
        assert data.shape == shape
