import numpy as np
from depthtensor import Tensor

from depthml.optimizers.sgd import SGD

def assert_close(t: Tensor, expected: np.ndarray):
    np.testing.assert_allclose(t.data, expected, rtol=1e-5)

def test_sgd_basic_step():
    """
    Test standard SGD update: w = w - lr * grad
    """
    lr = 0.1
    w_init = np.array([1.0, 2.0])
    grad = np.array([0.5, -0.5])

    t = Tensor(w_init.copy(), requires_grad=True)
    t.grad = grad.copy()

    optim = SGD([("w", t)], learning_rate=lr, momentum=0.0)
    optim.step()

    # expected: [1.0 - 0.1*0.5, 2.0 - 0.1*(-0.5)] = [0.95, 2.05]
    expected = w_init - lr * grad

    assert_close(t, expected)

def test_sgd_momentum():
    """
    Test SGD with momentum.
    v = m * v_prev + grad
    w = w - lr * v
    """
    lr = 0.1
    momentum = 0.9
    w_init = np.array([1.0])

    t = Tensor(w_init.copy(), requires_grad=True)
    optim = SGD([("w", t)], learning_rate=lr, momentum=momentum)

    # step 1
    grad1 = np.array([1.0])
    t.grad = grad1.copy()

    optim.step()

    # v1 = 0.9*0 + 1.0 = 1.0
    # w1 = 1.0 - 0.1*1.0 = 0.9
    assert_close(t, np.array([0.9]))

    # step 2
    grad2 = np.array([0.5])
    t.grad = grad2.copy()

    optim.step()

    # v2 = 0.9 * v1 + grad2
    # v2 = 0.9 * 1.0 + 0.5 = 1.4
    # w2 = w1 - lr * v2
    # w2 = 0.9 - 0.1 * 1.4 = 0.9 - 0.14 = 0.76
    assert_close(t, np.array([0.76]))

def test_sgd_weight_decay():
    """
    Test L2 regularization (weight decay).
    grad = grad + decay * w
    w = w - lr * grad
    """
    lr = 0.1
    decay = 0.01
    w_init = np.array([10.0])
    grad = np.array([1.0])

    t = Tensor(w_init.copy(), requires_grad=True)
    t.grad = grad.copy()

    optim = SGD([("w", t)], learning_rate=lr, weight_decay=decay)
    optim.step()

    # grad = 1.0 + 0.01 * 10.0 = 1.1
    # w = 10.0 - 0.1 * 1.1 = 10.0 - 0.11 = 9.89
    assert_close(t, np.array([9.89]))

def test_sgd_momentum_and_weight_decay():
    """
    Test both momentum and weight decay combined.
    """
    lr = 0.1
    momentum = 0.5
    decay = 0.1

    w_init = np.array([2.0])
    grad = np.array([1.0])

    t = Tensor(w_init.copy(), requires_grad=True)
    t.grad = grad.copy()

    optim = SGD([("w", t)], learning_rate=lr, momentum=momentum, weight_decay=decay)

    # step 1
    optim.step()

    # apply decay to grad: g' = 1.0 + 0.1*2.0 = 1.2
    # update velocity: v = 0.5*0 + 1.2 = 1.2
    # update param: w = 2.0 - 0.1*1.2 = 1.88
    assert_close(t, np.array([1.88]))

    # check if velocity state is preserved
    v_state = optim.velocities[id(t)]

    np.testing.assert_allclose(v_state, np.array([1.2]))