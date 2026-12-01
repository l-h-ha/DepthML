import pytest
import numpy as np
from depthtensor import Tensor

from depthml.layers.linear import Linear

def test_linear_init():
    """Test initialization of the Linear layer."""
    layer = Linear(units=32, name="dense_1")

    assert layer.units == 32
    assert layer.name == "dense_1"
    assert layer.built is False
    assert layer.w is None
    assert layer.b is None

def test_linear_build():
    """Test that build creates weights with correct shapes."""
    layer = Linear(units=10)
    input_shape = (5, 20)  # (Batch, Input_Features)

    layer.build(input_shape, device="cpu")

    assert layer.built is True
    assert isinstance(layer.w, Tensor)
    assert isinstance(layer.b, Tensor)

    # Weight shape: (Input_Features, Units) -> (20, 10)
    assert layer.w.shape == (20, 10)
    # Bias shape: (Units,) -> (10,)
    assert layer.b.shape == (10,)

    # Check gradients are enabled
    assert layer.w.requires_grad is True
    assert layer.b.requires_grad is True

def test_compute_output_shape_2d():
    """Test output shape calculation for standard 2D inputs (Batch, Features)."""
    layer = Linear(units=64)
    input_shape = (32, 128)

    output_shape = layer.compute_output_shape(input_shape)

    assert output_shape == (32, 64)

def test_compute_output_shape_3d():
    """Test output shape calculation for 3D inputs (Batch, Sequence, Features)."""
    layer = Linear(units=16)
    # e.g., Batch=10, Sequence Length=5, Embedding Dim=8
    input_shape = (10, 5, 8)

    output_shape = layer.compute_output_shape(input_shape)

    # Should preserve Batch and Sequence, change last dim
    assert output_shape == (10, 5, 16)

def test_call_build():
    """Test that calling the layer stays unbuilt until build is called"""
    layer = Linear(units=5)
    x = Tensor(np.random.randn(2, 4))

    # This should trigger build((4,), device) internally via Block.__call__
    with pytest.raises(AttributeError):
        _ = layer(x)

    layer.build((4,), device="cpu")
    y = layer(x)

    assert layer.built is True
    assert layer.w.shape == (4, 5)
    assert y.shape == (2, 5)

def test_device_placement_cpu():
    """Test that weights are created on the specified device."""
    layer = Linear(units=5)
    layer.build((10, 10), device="cpu")

    assert layer.w.device == "cpu"
    assert layer.b.device == "cpu"

def test_device_placement_cuda():
    """Test that weights are created on the specified device."""
    cp = pytest.importorskip("cupy")
    if not cp.is_available():
        pytest.skip("CUDA unavailable")

    layer = Linear(units=5)
    layer.build((10, 10), device="cuda")

    assert layer.w.device == "cuda"
    assert layer.b.device == "cuda"
