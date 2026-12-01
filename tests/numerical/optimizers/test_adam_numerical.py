import numpy as np
from depthtensor import Tensor

from depthml.optimizers.adam import Adam

def assert_close(t: Tensor, expected: np.ndarray, rtol=1e-5):
    np.testing.assert_allclose(t.data, expected, rtol=rtol)

def test_adam_step_1_math():
    """
    Verify the math of the very first step (t=1).
    """
    lr = 0.01
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8

    w_init = np.array([1.0])
    grad = np.array([0.1])

    t = Tensor(w_init.copy(), requires_grad=True)
    t.grad = grad.copy()

    optim = Adam(
        [("w", t)], learning_rate=lr, beta_1=beta_1, beta_2=beta_2, epsilon=eps
    )

    optim.step()

    m_1 = (1 - beta_1) * grad
    v_1 = (1 - beta_2) * (grad**2)

    m_hat = m_1 / (1 - beta_1)
    v_hat = v_1 / (1 - beta_2)
    expected_val = w_init - lr * m_hat / (np.sqrt(v_hat) + eps)

    assert_close(t, expected_val)
    assert_close(Tensor(optim.m[id(t)]), m_1)
    assert_close(Tensor(optim.v[id(t)]), v_1)

def test_adam_step_2_math():
    """
    Verify the math accumulates correctly over two steps.
    """
    lr = 0.1
    beta_1 = 0.9
    beta_2 = 0.999
    eps = 1e-8

    param = Tensor(np.array([0.0]), requires_grad=True)
    optim = Adam(
        [("w", param)], learning_rate=lr, beta_1=beta_1, beta_2=beta_2, epsilon=eps
    )

    g1 = np.array([1.0])
    param.grad = g1.copy()
    optim.step()
    after_first_step = param.data.copy()

    g2 = np.array([1.0])
    param.grad = g2.copy()
    optim.step()

    m2_expected = np.array([0.19])
    v2_expected = np.array([0.001999])
    m_hat = m2_expected / (1 - beta_1**2)
    v_hat = v2_expected / (1 - beta_2**2)
    expected_step = lr * m_hat / (np.sqrt(v_hat) + eps)

    assert_close(Tensor(optim.m[id(param)]), m2_expected)
    assert_close(Tensor(optim.v[id(param)]), v2_expected)
    assert_close(param, after_first_step - expected_step)

def test_adam_weight_decay():
    """
    Test that weight decay modifies the gradient before the Adam update logic.
    grad_used = grad + decay * param
    """
    decay = 0.1
    param = Tensor(np.array([10.0]), requires_grad=True)
    # A zero gradient isolates weight decay.
    param.grad = np.array([0.0])

    optim = Adam([("w", param)], learning_rate=0.01, weight_decay=decay)

    optim.step()

    expected = np.array([9.99])

    assert_close(param, expected, rtol=1e-4)

def test_adam_counts_updates_per_parameter():
    p = Tensor(2.0, requires_grad=True)
    q = Tensor(2.0, requires_grad=True)
    optim = Adam([p], learning_rate=0.1)
    ref = Adam([q], learning_rate=0.1)

    optim.step()
    optim.step()

    p.grad = np.array(1.0, dtype=p.dtype)
    q.grad = p.grad.copy()
    optim.step()
    ref.step()

    assert optim.t == 3
    assert_close(p, q.data)
