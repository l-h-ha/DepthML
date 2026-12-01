import numpy as np
from depthtensor import Tensor

from depthml.optimizers.rmsprop import RMSprop

def test_rmsprop_initialization_defaults():
    """Test that RMSprop initializes with correct default hyperparameters."""
    param = Tensor(np.zeros((2, 2)))
    params = [("weight", param)]

    optim = RMSprop(params, learning_rate=0.001)

    assert optim.learning_rate == 0.001
    assert optim.rho == 0.9
    assert optim.epsilon == 1e-7
    assert optim.weight_decay == 0.0

    # State should be empty initially
    assert optim.v == {}

def test_rmsprop_state_initialization_on_step():
    """Test that the squared gradient buffer (v) is created lazily."""
    param = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    # Set gradient so step() processes it
    param.grad = np.array([0.1, 0.1])

    params = [("w", param)]
    optim = RMSprop(params)

    # Before step
    assert len(optim.v) == 0

    optim.step()

    # After step
    param_id = id(param)

    assert param_id in optim.v

    # Check shape
    assert optim.v[param_id].shape == param.shape

def test_zero_grad_logic():
    """Test that zero_grad clears gradients."""
    t1 = Tensor(np.ones((2, 2)), requires_grad=True)
    t1.grad = np.ones((2, 2))

    optim = RMSprop([("t1", t1)])

    assert np.any(t1.grad != 0)
    optim.zero_grad()

    assert np.all(t1.grad == 0)

def test_ignore_params_without_grad():
    """Test that parameters with None grad are skipped safely."""
    t1 = Tensor(np.ones(1), requires_grad=True)
    # t1.grad is None

    optim = RMSprop([("t1", t1)])
    optim.step()

    # No state should be created for t1
    assert id(t1) not in optim.v
