import numpy as np
from depthtensor import Tensor

from depthml.optimizers.sgd import SGD

def test_sgd_initialization_defaults():
    """Test that SGD initializes with correct default values."""
    param = Tensor(np.zeros((2, 2)))
    params = [("weight", param)]

    optim = SGD(params, learning_rate=0.1)

    assert optim.learning_rate == 0.1
    assert optim.momentum == 0.0
    assert optim.weight_decay == 0.0
    assert optim.velocities == {}
    assert len(optim.parameters) == 1

def test_sgd_velocities_initialization_on_step():
    """Test that velocities are created lazily on the first step."""
    param = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    param.grad = np.array([0.1, 0.1])

    params = [("w", param)]
    optim = SGD(params, momentum=0.9)

    assert len(optim.velocities) == 0

    optim.step()

    assert id(param) in optim.velocities

    # Velocity shape should match param shape
    v = optim.velocities[id(param)]

    assert v.shape == param.shape
    # First velocity = grad (since v_prev=0) => [0.1, 0.1]
    np.testing.assert_array_almost_equal(v, np.array([0.1, 0.1]))

def test_zero_grad_logic():
    """Test that zero_grad clears gradients for all parameters."""
    t1 = Tensor(np.ones((2, 2)), requires_grad=True)
    t2 = Tensor(np.ones((2, 2)), requires_grad=True)

    t1.grad = np.ones((2, 2))
    t2.grad = np.full((2, 2), 5.0)

    params = [("t1", t1), ("t2", t2)]
    optim = SGD(params, learning_rate=0.01)

    assert np.any(t1.grad != 0)
    assert np.any(t2.grad != 0)

    optim.zero_grad()

    assert np.all(t1.grad == 0)
    assert np.all(t2.grad == 0)

def test_ignore_params_without_grad():
    """Test that step() safely ignores parameters with no gradient."""
    t1 = Tensor(np.ones(1), requires_grad=True)
    # t1 has no grad set (None)

    params = [("t1", t1)]
    optim = SGD(params, learning_rate=0.1)

    # Should not raise error
    optim.step()

    # Value should not change
    assert t1.data[0] == 1.0
