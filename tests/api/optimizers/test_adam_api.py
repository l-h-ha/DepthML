import numpy as np
from depthtensor import Tensor

from depthml.optimizers.adam import Adam

def test_adam_initialization_defaults():
    """Test that Adam initializes with correct default hyperparameters."""
    # Mock parameter list [(name, tensor)]
    param = Tensor(np.zeros((2, 2)))
    params = [("weight", param)]

    optim = Adam(params, learning_rate=0.001)

    assert optim.learning_rate == 0.001
    assert optim.beta_1 == 0.9
    assert optim.beta_2 == 0.999
    assert optim.epsilon == 1e-7
    assert optim.weight_decay == 0.0

    # State should be empty initially
    assert optim.m == {}
    assert optim.v == {}
    assert optim.t == 0

def test_adam_state_initialization_on_step():
    """Test that m and v buffers are created lazily on the first step."""
    param = Tensor(np.array([1.0, 2.0]), requires_grad=True)
    # Set gradient so step() doesn't skip it
    param.grad = np.array([0.1, 0.1])

    params = [("w", param)]
    optim = Adam(params)

    # Before step
    assert len(optim.m) == 0
    assert len(optim.v) == 0
    assert optim.t == 0

    optim.step()

    # After step
    assert optim.t == 1
    param_id = id(param)

    assert param_id in optim.m
    assert param_id in optim.v

    # Check shapes
    assert optim.m[param_id].shape == param.shape
    assert optim.v[param_id].shape == param.shape

def test_zero_grad_logic():
    """Test that zero_grad clears gradients."""
    t1 = Tensor(np.ones((2, 2)), requires_grad=True)
    t1.grad = np.ones((2, 2))

    optim = Adam([("t1", t1)])

    assert np.any(t1.grad != 0)
    optim.zero_grad()

    assert np.all(t1.grad == 0)

def test_ignore_params_without_grad():
    """Test that parameters with None grad are skipped safely."""
    t1 = Tensor(np.ones(1), requires_grad=True)
    # t1.grad is None

    optim = Adam([("t1", t1)])
    optim.step()

    # t should still increment (global counter), but no state created for t1
    assert optim.t == 1
    assert id(t1) not in optim.m
