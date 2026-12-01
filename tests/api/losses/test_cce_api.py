import pytest
import numpy as np

from depthtensor import Tensor
from depthml import Reduction
from depthml.losses.categorical_cross_entropy import CategoricalCrossentropy

def test_cce_initialization():
    """Test default initialization values."""
    loss = CategoricalCrossentropy()

    assert loss.name == "categorical_crossentropy"
    assert loss.training is True
    assert loss.built is False

def test_cce_call_returns_tensor():
    """Test that calling the loss returns a scalar Tensor."""
    loss = CategoricalCrossentropy()

    # batch=2, classes=3
    y_true = Tensor(np.array([[1, 0, 0], [0, 1, 0]]))
    y_pred = Tensor(np.array([[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]))

    out = loss(y_true, y_pred)

    assert isinstance(out, Tensor)
    assert out.ndim == 0
    assert out.size == 1

def test_cce_device_mismatch_error():
    """Test that mismatched devices raise a RuntimeError."""
    loss = CategoricalCrossentropy()

    y_true = Tensor(np.zeros((1, 2)), device="cpu")
    y_pred = Tensor(np.zeros((1, 2)), device="cpu")

    # Simulate a device mismatch without requiring CuPy.
    y_pred.device = "cuda"

    with pytest.raises(RuntimeError, match="mismatch"):
        loss(y_true, y_pred)

def test_cce_custom_name():
    """Test setting a custom name."""
    loss = CategoricalCrossentropy(name="custom_cce")

    assert loss.name == "custom_cce"

def test_cce_unreduced_output_shape():
    loss = CategoricalCrossentropy(reduction=Reduction.NONE)

    assert loss.compute_output_shape((2, 3, 4)) == (2, 3)
