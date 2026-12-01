import numpy as np

from numpy.testing import assert_allclose
from depthtensor import Tensor
from depthml.losses.categorical_cross_entropy import CategoricalCrossentropy
from depthml import Reduction

_rtol = 1e-7

def test_cce_forward_math_mean():
    """
    Verify forward pass with mean reduction.
    Formula: L = -mean(y_true * log(y_pred))
    """
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.5, 0.5]])

    loss_fn = CategoricalCrossentropy()
    out = loss_fn(
        Tensor(y_true_np, requires_grad=True), Tensor(y_pred_np, requires_grad=True)
    )

    epsilon = 1e-7
    clipped_pred = np.clip(y_pred_np, epsilon, 1.0 - epsilon)
    expected_val = -np.mean(y_true_np * np.log(clipped_pred))

    assert_allclose(out.data, expected_val, _rtol)

def test_cce_backward_grad_pred_mean():
    """
    Verify gradient of predictions with mean reduction.
    Formula: dL/d(y_pred) = -(y_true / y_pred) / N_elements
    """
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.5, 0.5]])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = CategoricalCrossentropy()
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    expected_grad = np.array([[-1.0, 0.0]])

    assert_allclose(y_pred.grad, expected_grad, _rtol)

def test_cce_backward_grad_true_mean():
    """
    Verify gradient of targets with mean reduction.
    Formula: dL/d(y_true) = -log(y_pred) / N_elements
    """
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.1, 0.9]])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = CategoricalCrossentropy()
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    epsilon = 1e-7
    clipped = np.clip(y_pred_np, epsilon, 1.0 - epsilon)
    expected_grad = -0.5 * np.log(clipped)

    assert_allclose(y_true.grad, expected_grad, _rtol)

def test_cce_forward_math_sum():
    """
    Verify forward pass with sum reduction.
    Formula: L = -sum(y_true * log(y_pred))
    """
    y_true_np = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_pred_np = np.array([[0.5, 0.5], [0.2, 0.8]])

    loss_fn = CategoricalCrossentropy(reduction=Reduction.SUM)
    out = loss_fn(
        Tensor(y_true_np, requires_grad=True), Tensor(y_pred_np, requires_grad=True)
    )

    epsilon = 1e-7
    clipped_pred = np.clip(y_pred_np, epsilon, 1.0 - epsilon)
    expected_val = -np.sum(y_true_np * np.log(clipped_pred))

    assert_allclose(out.data, expected_val, _rtol)

def test_cce_backward_grad_pred_sum():
    """
    Verify gradient of predictions with sum reduction.
    Formula: dL/d(y_pred) = -(y_true / y_pred)
    """
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.5, 0.5]])

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = CategoricalCrossentropy(reduction=Reduction.SUM)
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    expected_grad = -1.0 * (y_true_np / y_pred_np)

    assert_allclose(y_pred.grad, expected_grad, _rtol)

def test_cce_backward_grad_true_sum():
    """
    Verify gradient of targets with sum reduction.
    Formula: dL/d(y_true) = -log(y_pred)
    """
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.1, 0.9]])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = CategoricalCrossentropy(reduction=Reduction.SUM)
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    epsilon = 1e-7
    clipped = np.clip(y_pred_np, epsilon, 1.0 - epsilon)
    expected_grad = -1.0 * np.log(clipped)

    assert_allclose(y_true.grad, expected_grad, _rtol)

def test_cce_forward_math_none():
    """
    Verify forward pass with no reduction.
    Formula: L = -sum(y_true * log(y_pred), axis=-1)
    """
    y_true_np = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_pred_np = np.array([[0.8, 0.2], [0.1, 0.9]])

    loss_fn = CategoricalCrossentropy(reduction=Reduction.NONE)
    out = loss_fn(Tensor(y_true_np), Tensor(y_pred_np, requires_grad=True))

    epsilon = 1e-7
    clipped_pred = np.clip(y_pred_np, epsilon, 1.0 - epsilon)
    expected_val = -np.sum(y_true_np * np.log(clipped_pred), axis=-1)

    assert_allclose(out.data, expected_val, _rtol)

def test_cce_backward_grad_pred_none():
    """
    Verify gradient of predictions with no reduction and upstream broadcasting.
    Formula: dL/d(y_pred) = -(y_true / y_pred) * upstream_grad
    """
    y_true_np = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_pred_np = np.array([[0.5, 0.5], [0.5, 0.5]])

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = CategoricalCrossentropy(reduction=Reduction.NONE)
    loss = loss_fn(y_true, y_pred)

    upstream_grad = np.array([1.0, 2.0])
    loss.backward(upstream_grad)

    local_grad = -1.0 * (y_true_np / y_pred_np)
    expected_grad = local_grad * np.expand_dims(upstream_grad, axis=-1)

    assert_allclose(y_pred.grad, expected_grad, _rtol)

def test_cce_backward_grad_true_none():
    """
    Verify gradient of targets with no reduction and upstream broadcasting.
    Formula: dL/d(y_true) = -log(y_pred) * upstream_grad
    """
    y_true_np = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_pred_np = np.array([[0.1, 0.9], [0.8, 0.2]])

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = CategoricalCrossentropy(reduction=Reduction.NONE)
    loss = loss_fn(y_true, y_pred)

    upstream_grad = np.array([2.0, 0.5])
    loss.backward(upstream_grad)

    epsilon = 1e-7
    clipped = np.clip(y_pred_np, epsilon, 1.0 - epsilon)
    local_grad = -1.0 * np.log(clipped)

    expected_grad = local_grad * np.expand_dims(upstream_grad, axis=-1)

    assert_allclose(y_true.grad, expected_grad, _rtol)

def test_cce_clipping_stability():
    """
    Verify inputs (0.0 or 1.0) do not cause NaN/Inf via log(0) due to epsilon clipping.
    """
    y_true = Tensor(np.array([[1.0]]), requires_grad=True)
    y_pred = Tensor(np.array([[0.0]]), requires_grad=True)

    loss_fn = CategoricalCrossentropy()
    out = loss_fn(y_true, y_pred)

    assert np.isfinite(out.data)
    assert out.data > 0

def test_cce_backward_clips_outside_probability_bounds():
    y_true = Tensor(np.array([1.0, 1.0, 1.0]))
    y_pred = Tensor(np.array([0.0, 1.0, 0.5]), requires_grad=True)

    loss = CategoricalCrossentropy(reduction=Reduction.SUM)(y_true, y_pred)
    loss.backward()

    assert_allclose(y_pred.grad, [0.0, 0.0, -2.0])

def test_cce_float16_probability_bounds():
    y_true = Tensor(np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float16))
    y_pred = Tensor(np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float16), requires_grad=True)

    loss = CategoricalCrossentropy(reduction=Reduction.NONE)(y_true, y_pred)
    loss.backward(np.ones(2, dtype=np.float16))

    bounds = np.array([1e-7, 1.0 - 1e-7], dtype=np.float32)

    assert loss.dtype == np.float16
    assert_allclose(loss.data, -np.log(bounds).astype(np.float16), atol=0)
    assert_allclose(y_pred.grad, np.zeros((2, 2)))
