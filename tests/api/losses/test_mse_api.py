import pytest
import numpy as np

from depthtensor import Tensor
from depthml import Reduction
from depthml.losses.mean_squared_error import MeanSquaredError

def test_mse_initialization():
    """Test default initialization values."""
    loss = MeanSquaredError()

    assert loss.name == "mean_squared_error"
    assert loss.training is True
    assert loss.built is False

def test_mse_call_returns_tensor():
    """Test that calling the loss returns a scalar Tensor."""
    loss = MeanSquaredError()

    # batch=2, features=3
    y_true = Tensor(np.random.randn(2, 3))
    y_pred = Tensor(np.random.randn(2, 3))

    out = loss(y_true, y_pred)

    assert isinstance(out, Tensor)
    assert out.ndim == 0
    assert out.size == 1

def test_mse_device_mismatch_error():
    """Test that mismatched devices raise a RuntimeError."""
    loss = MeanSquaredError()

    y_true = Tensor(np.zeros((1, 2)), device="cpu")
    y_pred = Tensor(np.zeros((1, 2)), device="cpu")

    # Simulate a device mismatch without requiring CuPy.
    y_pred.device = "cuda"

    with pytest.raises(RuntimeError, match="mismatch"):
        loss(y_true, y_pred)

def test_mse_custom_name():
    """Test setting a custom name."""
    loss = MeanSquaredError(name="custom_mse")

    assert loss.name == "custom_mse"

def test_mse_unreduced_output_shape():
    loss = MeanSquaredError(reduction=Reduction.NONE)

    assert loss.compute_output_shape((2, 3, 4)) == (2, 3, 4)
