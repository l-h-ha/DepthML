import numpy as np

from depthtensor import Tensor
from depthml.layers.flatten import FlattenFunc

def test_forward_pass_math():
    flatten_func = FlattenFunc()

    # Shape: (N=2, C=3, H=2, W=2)
    # Total elements per batch = 3 * 2 * 2 = 12
    data = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
    x = Tensor(data, requires_grad=True, device="cpu")

    out = flatten_func(x)

    expected_shape = (2, 12)

    assert out.shape == expected_shape

    # Verify the data was flattened correctly per batch
    np.testing.assert_allclose(out.data[0], np.arange(12))
    np.testing.assert_allclose(out.data[1], np.arange(12, 24))

def test_backward_pass_math():
    flatten_func = FlattenFunc()

    data = np.ones((2, 3, 4, 4), dtype=np.float32)
    x = Tensor(data, requires_grad=True, device="cpu")

    out = flatten_func(x)

    out.backward(np.full(out.shape, 2.0, dtype=np.float32))

    # Gradients should simply be reshaped back to the original input shape
    expected_dx = np.full((2, 3, 4, 4), 2.0, dtype=np.float32)

    np.testing.assert_allclose(x.grad, expected_dx)
    assert x.grad.shape == (2, 3, 4, 4)

def test_non_contiguous_array():
    flatten_func = FlattenFunc()

    source = Tensor(np.ones((3, 2, 4, 4), dtype=np.float32), requires_grad=True)
    x = source.transpose((1, 0, 2, 3))
    data = x.data
    out = flatten_func(x)

    assert x.data is data
    assert not x.data.flags.c_contiguous
    assert out.data.flags.c_contiguous
    assert out.shape == (2, 3 * 4 * 4)

    out.backward()

    np.testing.assert_array_equal(source.grad, np.ones_like(source.data))
