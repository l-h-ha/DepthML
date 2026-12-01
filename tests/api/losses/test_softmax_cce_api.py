import pytest
import numpy as np

from depthtensor import Tensor
from depthml import Reduction
from depthml.losses.softmax_categorical_cross_entropy import (
    SoftmaxCategoricalCrossentropy,
)

def test_softmax_cce_initialization():
    """Test default initialization values."""
    loss = SoftmaxCategoricalCrossentropy()

    assert loss.name == "softmax_categorical_crossentropy"
    assert loss.training is True
    assert loss.built is False

def test_softmax_cce_returns_scalar_tensor():
    """Test that calling the loss returns a scalar Tensor."""
    loss = SoftmaxCategoricalCrossentropy()

    y_true = Tensor(np.array([[1, 0], [0, 1]]))
    y_pred = Tensor(np.array([[2.0, 0.5], [0.1, 1.5]]))

    out = loss(y_true, y_pred)

    assert isinstance(out, Tensor)
    assert out.ndim == 0
    assert out.size == 1

def test_softmax_cce_device_mismatch_error():
    """Test that mismatched devices raise a RuntimeError."""
    loss = SoftmaxCategoricalCrossentropy()

    y_true = Tensor(np.zeros((1, 2)), device="cpu")
    y_pred = Tensor(np.zeros((1, 2)), device="cpu")

    # Simulate a device mismatch without requiring CuPy.
    y_pred.device = "cuda"

    with pytest.raises(RuntimeError, match="mismatch"):
        loss(y_true, y_pred)

def test_softmax_cce_custom_name():
    """Test setting a custom name."""
    loss = SoftmaxCategoricalCrossentropy(name="custom_softmax_cce")

    assert loss.name == "custom_softmax_cce"

def test_softmax_cce_unreduced_output_shape():
    loss = SoftmaxCategoricalCrossentropy(reduction=Reduction.NONE)

    assert loss.compute_output_shape((2, 3, 4)) == (2, 3)
