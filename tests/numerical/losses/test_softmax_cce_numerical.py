import numpy as np

from depthtensor import Tensor
from depthml import Reduction
from numpy.testing import assert_allclose
from depthml.losses.softmax_categorical_cross_entropy import (
    SoftmaxCategoricalCrossentropy,
)

def stable_softmax_numpy(x: np.ndarray) -> np.ndarray:
    """Helper for manual stable softmax calculation."""
    exps = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)

def test_softmax_cce_forward_math():
    """Verify forward pass matches numpy stable softmax + CCE calculation."""
    y_true_np = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    y_pred_np = np.array([[3.0, 1.0, 0.1], [0.5, 2.5, 0.2]])

    loss_fn = SoftmaxCategoricalCrossentropy()
    out = loss_fn(Tensor(y_true_np), Tensor(y_pred_np))

    # manual calculation
    probs = stable_softmax_numpy(y_pred_np)
    epsilon = 1e-7
    probs_clipped = np.clip(probs, epsilon, 1.0 - epsilon)
    expected_loss = -np.mean(np.sum(y_true_np * np.log(probs_clipped), axis=-1))

    assert_allclose(actual=out.data, desired=expected_loss, rtol=1e-7)

def test_softmax_cce_backward_grad_pred():
    """
    Verify dL/d(y_pred) = (probs - y_true) / N.
    """
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.0, 0.0]])  # softmax = [0.5, 0.5]

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = SoftmaxCategoricalCrossentropy()
    loss = loss_fn(y_true, y_pred)

    # manual calculation

    probs = stable_softmax_numpy(y_pred_np)
    epsilon = 1e-7
    probs_clipped = np.clip(probs, epsilon, 1.0 - epsilon)
    expected_loss = -np.mean(np.sum(y_true_np * np.log(probs_clipped), axis=-1))

    assert_allclose(actual=loss.data, desired=expected_loss, rtol=1e-7)
    loss.backward()

    # manual gradient calculation:
    # probs = [0.5, 0.5]
    # N = 1 (batch size)
    # grad = (probs - y_true) / N
    # grad = ([0.5, 0.5] - [1.0, 0.0]) / 1 = [-0.5, 0.5]

    expected_grad = np.array([[-0.5, 0.5]])

    assert_allclose(actual=y_pred.grad, desired=expected_grad, rtol=1e-7)

def test_softmax_cce_backward_grad_true():
    """Verify dL/d(y_true) = -log(probs) / N."""
    y_true_np = np.array([[1.0, 0.0]])
    y_pred_np = np.array([[0.0, 0.0]])  # softmax = [0.5, 0.5]

    y_true = Tensor(y_true_np, requires_grad=True)
    y_pred = Tensor(y_pred_np)

    loss_fn = SoftmaxCategoricalCrossentropy()
    loss = loss_fn(y_true, y_pred)

    loss.backward()

    # Manual gradient calculation:
    # probs = [0.5, 0.5]
    # N = 1 (batch size)
    # grad = -log(probs) / N
    # -log(0.5) approx 0.693147

    epsilon = 1e-7
    probs = stable_softmax_numpy(y_pred_np)
    probs_clipped = np.clip(probs, epsilon, 1.0 - epsilon)
    expected_grad = -np.log(probs_clipped) / y_true_np.shape[0]

    assert_allclose(actual=y_true.grad, desired=expected_grad, rtol=1e-7)

def test_softmax_cce_batch_scaling():
    """Verify that gradients scale correctly with batch size."""
    # batch size 2
    y_true_np = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_pred_np = np.array([[0.0, 0.0], [0.0, 0.0]])  # probs: 0.5 everywhere

    y_true = Tensor(y_true_np)
    y_pred = Tensor(y_pred_np, requires_grad=True)

    loss_fn = SoftmaxCategoricalCrossentropy()
    loss = loss_fn(y_true, y_pred)
    loss.backward()

    # grad should be divided by batch_size (2)
    # (0.5 - 1.0) / 2 = -0.25
    expected_grad = np.array([[-0.25, 0.25], [0.25, -0.25]])

    assert_allclose(actual=y_pred.grad, desired=expected_grad, rtol=1e-7)

def test_softmax_cce_zero_loss():
    """Test that loss is exactly 0.0 when input matches target perfectly."""
    y_true = Tensor(np.array([0.0, 0.0, 1.0]))
    y_pred = Tensor(np.array([-20.0, -20.0, 20.0]), requires_grad=True) # high values for confidence

    loss_fn = SoftmaxCategoricalCrossentropy()
    out = loss_fn(y_true, y_pred)

    assert_allclose(actual=out.data, desired=0.0, atol=1e-6)

def test_softmax_cce_backward_large_wrong_logit():
    y_true = Tensor(np.array([1.0, 0.0]), requires_grad=True)
    y_pred = Tensor(np.array([-1000.0, 1000.0]), requires_grad=True)

    loss = SoftmaxCategoricalCrossentropy()(y_true, y_pred)
    loss.backward()

    assert_allclose(loss.data, 2000.0)
    assert_allclose(y_true.grad, [2000.0, 0.0])
    assert_allclose(y_pred.grad, [-1.0, 1.0])

def test_softmax_cce_backward_broadcast_weights():
    y_true = Tensor(np.array([[[2.0, 0.0]], [[0.0, 3.0]]]), requires_grad=True)
    y_pred = Tensor(np.zeros((2, 3, 2)), requires_grad=True)

    loss = SoftmaxCategoricalCrossentropy(reduction=Reduction.NONE)(y_true, y_pred)
    seed = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    loss.backward(seed)

    assert_allclose(loss.data, np.log(2.0) * np.broadcast_to([[2.0], [3.0]], (2, 3)))
    assert_allclose(y_true.grad, np.log(2.0) * np.array([[[6.0, 6.0]], [[15.0, 15.0]]]))
    assert_allclose(y_pred.grad, seed[..., None] * np.array([[[-1.0, 1.0]], [[1.5, -1.5]]]))

def test_softmax_cce_float16_many_classes():
    target = np.zeros(65536, dtype=np.float16)
    target[0] = 1.0
    y_pred = Tensor(np.zeros_like(target), requires_grad=True)

    loss = SoftmaxCategoricalCrossentropy()(Tensor(target), y_pred)
    loss.backward()

    assert loss.dtype == y_pred.dtype
    assert_allclose(loss.data, np.float16(np.log(target.size)))
    assert_allclose(y_pred.grad[0], -1.0)
    assert_allclose(y_pred.grad[1:], 1.0 / target.size)

def test_softmax_cce_zero_weight_with_masked_and_far_apart_logits():
    limit = np.finfo(np.float32).max
    logits = np.array([[0.0, -np.inf, 0.0], [limit, -limit, -limit]], dtype=np.float32)
    y_true = Tensor(np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32))
    y_pred = Tensor(logits, requires_grad=True)

    loss_fn = SoftmaxCategoricalCrossentropy(reduction=Reduction.NONE)
    with np.errstate(over="raise", invalid="raise"):
        loss = loss_fn(y_true, y_pred)
        loss.backward(np.ones(2, dtype=np.float32))

    assert loss.dtype == np.float32
    assert_allclose(loss.data, [np.log(2.0), 0.0])
    assert_allclose(y_pred.grad, [[-0.5, 0.0, 0.5], [0.0, 0.0, 0.0]])
