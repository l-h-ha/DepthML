import numpy as np
from depthtensor import Tensor

from depthml.optimizers.rmsprop import RMSprop

def assert_close(t: Tensor, expected: np.ndarray, rtol=1e-5):
    np.testing.assert_allclose(t.data, expected, rtol=rtol)

def test_rmsprop_step_1_math():
    """
    Verify the math of the first step.
    Initialize v=0.
    """
    lr = 0.01
    rho = 0.9
    eps = 1e-8

    w_init = np.array([1.0])
    grad = np.array([0.5])

    t = Tensor(w_init.copy(), requires_grad=True)
    t.grad = grad.copy()

    optim = RMSprop(
        [("w", t)],
        learning_rate=lr,
        rho=rho,
        epsilon=eps
    )

    optim.step()

    v_1 = (1.0 - rho) * (grad ** 2)
    denom = np.sqrt(v_1) + eps
    update = lr * grad / denom
    expected_w = w_init - update

    assert_close(t, expected_w)

    v_state = optim.v[id(t)]
    np.testing.assert_allclose(v_state, v_1, rtol=1e-5)

def test_rmsprop_step_2_math():
    """
    Verify the math accumulates correctly over two steps.
    """
    lr = 0.1
    rho = 0.9
    eps = 1e-8

    param = Tensor(np.array([0.0]), requires_grad=True)
    optim = RMSprop([("w", param)], learning_rate=lr, rho=rho, epsilon=eps)

    g1 = np.array([1.0])
    param.grad = g1.copy()
    optim.step()

    g2 = np.array([2.0])
    param.grad = g2.copy()
    optim.step()

    # v2 = 0.9*0.1 + 0.1*2**2
    expected_v2 = np.array([0.49])
    v_state = optim.v[id(param)]

    np.testing.assert_allclose(v_state, expected_v2, rtol=1e-5)

def test_rmsprop_weight_decay():
    """
    Test that weight decay modifies the gradient before the RMSprop update.
    """
    decay = 0.1
    param = Tensor(np.array([10.0]), requires_grad=True)
    # A zero gradient isolates weight decay.
    param.grad = np.array([0.0])

    optim = RMSprop([("w", param)], learning_rate=0.01, rho=0.9, weight_decay=decay)

    optim.step()

    # Effective gradient = 0.1*10.
    g_eff = 1.0
    expected_update = 0.01 * g_eff / (np.sqrt(0.1) + 1e-7)
    expected_w = 10.0 - expected_update

    assert_close(param, np.array([expected_w]), rtol=1e-4)
