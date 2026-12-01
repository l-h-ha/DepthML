import numpy as np
import pytest

from depthtensor import Tensor
from depthml.layers.pooling import MaxPool2DFunc

class TestMaxPooling2DNumerical:
    @pytest.fixture
    def sample_input(self):
        # Shape: (N=1, C=1, H=4, W=4)
        data = np.array(
            [
                [
                    [
                        [1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0],
                        [9.0, 10.0, 11.0, 12.0],
                        [13.0, 14.0, 15.0, 16.0],
                    ]
                ]
            ],
            dtype=np.float32,
        )
        return Tensor(data, requires_grad=True, device="cpu")

    def test_forward_pass_math(self, sample_input):
        pool_func = MaxPool2DFunc()

        # 2x2 pool, stride 2 (default when stride is None)
        out_tensor = pool_func(sample_input, kernel_size=2)

        # The max values in the four 2x2 quadrants are 6, 8, 14, and 16
        expected_out = np.array([[[[6.0, 8.0], [14.0, 16.0]]]], dtype=np.float32)

        np.testing.assert_allclose(out_tensor.data, expected_out)
        assert out_tensor.shape == (1, 1, 2, 2)

    def test_backward_pass_math(self, sample_input):
        pool_func = MaxPool2DFunc()

        out_tensor = pool_func(sample_input, kernel_size=2)

        # Simulate incoming gradients of all 1s and backward pass
        out_tensor.backward(np.ones_like(out_tensor.data))

        # Gradients should ONLY flow to the indices of the max values (6, 8, 14, 16)
        expected_dx = np.array(
            [
                [
                    [
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 1.0],
                    ]
                ]
            ],
            dtype=np.float32,
        )

        np.testing.assert_allclose(sample_input.grad, expected_dx)

    def test_padding_and_stride(self):
        pool_func = MaxPool2DFunc()
        data = np.ones((1, 1, 3, 3), dtype=np.float32)
        x = Tensor(data, requires_grad=False, device="cpu")

        # kernel 3, stride 1, padding 1 -> should maintain 3x3 shape
        out = pool_func(x, kernel_size=3, stride=1, padding=1)

        assert out.shape == (1, 1, 3, 3)
