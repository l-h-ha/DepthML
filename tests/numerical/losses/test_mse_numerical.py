import numpy as np

from numpy.testing import assert_allclose
from depthtensor import Tensor
from depthml.losses.mean_squared_error import MeanSquaredError
from depthml import Reduction

_rtol = 1e-7

def test_mse_integer_difference_does_not_wrap():
    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    cases = [
        (np.uint8, [0], [20], [400.0]),
        (np.int8, [-120], [120], [57600.0]),
        (np.int64, [-2**63, 2**63 - 1], [-2**63 + 1, -2**63], [1.0, float(2**64 - 1)**2]),
    ]

    for dtype, target, prediction, expected in cases:
        y_true = Tensor(np.array(target, dtype=dtype))
        y_pred = Tensor(np.array(prediction, dtype=dtype))
        loss = loss_fn(y_true, y_pred)
        assert_allclose(loss.data, expected)
        assert loss.dtype == (np.int64 if np.dtype(dtype).itemsize < 4 else np.float64)

def test_mse_forward_math_mean():
    """
    Verify forward pass with mean reduction.
    Formula: L = mean((y_true - y_pred)^2)
    """
    y_true_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred_np = np.array([[1.1, 1.9], [3.2, 3.8]])

    loss_fn = MeanSquaredError(reduction=Reduction.MEAN)
    out = loss_fn(Tensor(y_true_np), Tensor(y_pred_np))

    diff = y_true_np - y_pred_np
    expected_val = np.mean(diff**2)

    assert_allclose(out.data, expected_val, _rtol)

def test_mse_backward_grad_pred_mean():
    """
    Verify dL/d(y_pred) = -2/N * (y_true - y_pred)
    """
    y_true_np = np.array([1.0, 2.0])
    y_pred_np = np.array([1.5, 2.5])

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = MeanSquaredError(reduction=Reduction.MEAN)
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    diff = y_true_np - y_pred_np
    N = y_pred_np.size
    expected_grad = -2.0 * diff / N

    assert_allclose(y_pred.grad, expected_grad, _rtol)

def test_mse_backward_grad_true_mean():
    """
    Verify dL/d(y_true) = 2/N * (y_true - y_pred)
    """
    y_true_np = np.array([10.0])
    y_pred_np = np.array([5.0])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np)

    loss_fn = MeanSquaredError(reduction=Reduction.MEAN)
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    diff = y_true_np - y_pred_np
    N = y_true_np.size
    expected_grad = 2.0 * diff / N

    assert_allclose(y_true.grad, expected_grad)

def test_mse_forward_math_sum():
    """
    Verify forward pass with sum reduction.
    Formula: L = sum((y_true - y_pred)^2)
    """
    y_true_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred_np = np.array([[1.1, 1.9], [3.2, 3.8]])

    loss_fn = MeanSquaredError(reduction=Reduction.SUM)
    out = loss_fn(Tensor(y_true_np), Tensor(y_pred_np))

    diff = y_true_np - y_pred_np
    expected_val = np.sum(diff**2)

    assert_allclose(out.data, expected_val, _rtol)

def test_mse_backward_grad_pred_sum():
    """
    Verify dL/d(y_pred) = -2 * (y_true - y_pred)
    """
    y_true_np = np.array([[1.0, 2.0]])
    y_pred_np = np.array([[1.5, 2.5]])

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = MeanSquaredError(reduction=Reduction.SUM)
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    diff = y_true_np - y_pred_np
    expected_grad = -2.0 * diff

    assert_allclose(y_pred.grad, expected_grad, _rtol)

def test_mse_backward_grad_true_sum():
    """
    Verify dL/d(y_true) = 2 * (y_true - y_pred)
    """
    y_true_np = np.array([[10.0, 0.0]])
    y_pred_np = np.array([[5.0, 1.0]])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np)

    loss_fn = MeanSquaredError(reduction=Reduction.SUM)
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    diff = y_true_np - y_pred_np
    expected_grad = 2.0 * diff

    assert_allclose(y_true.grad, expected_grad, _rtol)

def test_mse_forward_math_none():
    """
    Verify forward pass with no reduction.
    Formula: L = (y_true - y_pred)^2  (Element-wise)
    """
    y_true_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred_np = np.array([[1.1, 1.9], [3.2, 3.8]])

    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    out = loss_fn(Tensor(y_true_np), Tensor(y_pred_np))

    diff = y_true_np - y_pred_np
    expected_val = diff**2

    assert_allclose(out.data, expected_val, _rtol)

def test_mse_backward_grad_pred_none():
    """
    Verify dL/d(y_pred) with upstream grad broadcasting.
    Formula: dL/d(y_pred) = -2 * (y_true - y_pred) * upstream_grad
    """
    y_true_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred_np = np.array([[1.5, 2.5], [3.5, 4.5]])

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    loss = loss_fn(y_true, y_pred)

    # Upstream grad matching the unreduced output shape
    upstream_grad = np.array([[1.0, 0.5], [2.0, 1.0]])
    loss.backward(upstream_grad)

    diff = y_true_np - y_pred_np
    expected_grad = -2.0 * diff * upstream_grad

    assert_allclose(y_pred.grad, expected_grad, _rtol)

def test_mse_backward_grad_true_none():
    """
    Verify dL/d(y_true) with upstream grad broadcasting.
    Formula: dL/d(y_true) = 2 * (y_true - y_pred) * upstream_grad
    """
    y_true_np = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred_np = np.array([[1.5, 2.5], [3.5, 4.5]])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np)

    loss_fn = MeanSquaredError(reduction=Reduction.NONE)
    loss = loss_fn(y_true, y_pred)

    upstream_grad = np.array([[1.0, 0.5], [2.0, 1.0]])
    loss.backward(upstream_grad)

    diff = y_true_np - y_pred_np
    expected_grad = 2.0 * diff * upstream_grad

    assert_allclose(y_true.grad, expected_grad, _rtol)

def test_mse_zero_loss():
    """Test that loss is exactly 0.0 when input matches target perfectly."""
    y_true = Tensor(np.array([1.0, 2.0, 3.0]))
    y_pred = Tensor(np.array([1.0, 2.0, 3.0]))

    loss_fn = MeanSquaredError()
    out = loss_fn(y_true, y_pred)

    assert_allclose(actual=out.data, desired=0.0, atol=1e-6)

def test_mse_backward_broadcast_mean():
    y_true = Tensor(np.array([[1.0], [2.0]]), requires_grad=True)
    y_pred = Tensor(np.array([2.0, 3.0, 4.0]), requires_grad=True)

    loss = MeanSquaredError()(y_true, y_pred)
    loss.backward()

    assert_allclose(loss.data, 19.0 / 6.0)
    assert_allclose(y_true.grad, [[-2.0], [-1.0]])
    assert_allclose(y_pred.grad, [1.0 / 3.0, 1.0, 5.0 / 3.0])
