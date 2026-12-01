from unittest.mock import MagicMock, patch
from depthtensor import float64
from depthml.initializers.ones import Ones

class TestOnesAPI:
    def test_ones_call_delegation(self):
        initializer = Ones()
        shape = (128, 64)
        test_device = "cuda"
        test_requires_grad = True
        test_dtype = float64

        with patch("depthml.initializers.ones.ones") as mock_ones:
            mock_tensor = MagicMock(name="MockTensor")
            mock_ones.return_value = mock_tensor

            result = initializer(
                shape=shape,
                device=test_device,
                requires_grad=test_requires_grad,
                dtype=test_dtype,
            )

            mock_ones.assert_called_once_with(
                shape=shape,
                device=test_device,
                requires_grad=test_requires_grad,
                dtype=test_dtype,
            )

            assert result == mock_tensor

    def test_name_property(self):
        initializer = Ones(name="custom_ones")

        assert initializer.name == "custom_ones"
