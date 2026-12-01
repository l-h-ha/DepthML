import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from depthtensor import float32, float64
from depthml.initializers.kaiming import KaimingUniform, KaimingNormal

@pytest.fixture
def mock_compute_fans():
    with patch("depthml.initializers.kaiming.BaseInitializer.compute_fans") as mock:
        mock.return_value = (100, 200)  # fan_in = 100, fan_out = 200
        yield mock

class TestKaimingUniformAPI:
    def test_kaiming_uniform_fan_in(self, mock_compute_fans):
        initializer = KaimingUniform(a=0.0, mode="fan_in")
        shape = (100, 200)

        with patch("depthml.initializers.kaiming.uniform") as mock_uniform:
            mock_uniform.return_value = MagicMock(name="MockTensor")

            result = initializer(
                shape=shape, device="cpu", requires_grad=True, dtype=float32
            )

            gain = np.sqrt(2.0)
            std = gain / np.sqrt(100)
            expected_limit = np.sqrt(3.0) * std

            mock_uniform.assert_called_once_with(
                low=-expected_limit,
                high=expected_limit,
                size=shape,
                device="cpu",
                requires_grad=True,
                dtype=float32,
            )
            assert result == mock_uniform.return_value

    def test_kaiming_uniform_fan_out_with_a(self, mock_compute_fans):
        initializer = KaimingUniform(a=1.0, mode="fan_out")
        shape = (100, 200)

        with patch("depthml.initializers.kaiming.uniform") as mock_uniform:
            initializer(shape=shape, device="cpu", requires_grad=False, dtype=float32)

            gain = np.sqrt(2.0 / 2.0)
            std = gain / np.sqrt(200)
            expected_limit = np.sqrt(3.0) * std

            args, kwargs = mock_uniform.call_args
            np.testing.assert_allclose(kwargs["high"], expected_limit)
            np.testing.assert_allclose(kwargs["low"], -expected_limit)

class TestKaimingNormalAPI:
    def test_kaiming_normal_call(self, mock_compute_fans):
        initializer = KaimingNormal(a=0.0, mode="fan_in")
        shape = (100, 200)

        with patch("depthml.initializers.kaiming.randn") as mock_randn:
            mock_tensor = MagicMock()
            data = mock_tensor.data
            mock_randn.return_value = mock_tensor

            result = initializer(shape=shape, device="cuda", requires_grad=False, dtype=float64)

            gain = np.sqrt(2.0, dtype=float64)
            expected_std = gain / np.sqrt(100, dtype=float64)

            mock_randn.assert_called_once_with(
                100,
                200,
                device="cuda",
                requires_grad=False,
                dtype=float64,
            )

            data.__imul__.assert_called_once_with(expected_std)
            assert result is mock_tensor
