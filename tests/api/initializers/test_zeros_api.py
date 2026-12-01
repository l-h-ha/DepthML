from unittest.mock import MagicMock, patch
from depthtensor import float64
from depthml.initializers.zeros import Zeros

class TestZerosAPI:
    def test_zeros_call_delegation(self):
        initializer = Zeros()
        shape = (128, 64)
        test_device = "cuda"
        test_requires_grad = True
        test_dtype = float64

        with patch("depthml.initializers.zeros.zeros") as mock_zeros:
            mock_tensor = MagicMock(name="MockTensor")
            mock_zeros.return_value = mock_tensor

            result = initializer(
                shape=shape,
                device=test_device,
                requires_grad=test_requires_grad,
                dtype=test_dtype,
            )

            mock_zeros.assert_called_once_with(
                shape=shape,
                device=test_device,
                requires_grad=test_requires_grad,
                dtype=test_dtype,
            )

            assert result == mock_tensor

    def test_name_property(self):
        initializer = Zeros(name="custom_zeros")

        assert initializer.name == "custom_zeros"
