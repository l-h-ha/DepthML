import numpy as np

from depthtensor import float32
from depthml.initializers.zeros import Zeros

_atol = 1e-7

class TestZerosNumerical:
    def test_statistical_properties(self):
        initializer = Zeros()
        shape = (500, 500)

        tensor = initializer(shape, device="cpu", requires_grad=False, dtype=float32)
        data = tensor.data

        assert np.all(data == 0.0), "Not all elements are 0.0"
        np.testing.assert_allclose(np.mean(data), 0.0, atol=_atol)
        np.testing.assert_allclose(np.var(data), 0.0, atol=_atol)
        assert data.shape == shape
