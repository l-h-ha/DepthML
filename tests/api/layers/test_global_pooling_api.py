import numpy as np

from depthtensor import Tensor
from depthml.layers.global_pooling import GlobalAveragePooling2D

def test_compute_output_shape():
    layer = GlobalAveragePooling2D()

    # Input shape typically passed as (C, H, W) to layer builders
    in_shape = (64, 32, 32)
    out_shape = layer.compute_output_shape(in_shape)

    # Should drop spatial dims and return (C,)
    assert out_shape == (64,)

def test_build_method():
    layer = GlobalAveragePooling2D()

    assert not hasattr(layer, "built") or not layer.built

    layer.build(input_shape=(128, 16, 16), device="cuda")

    assert layer.built is True

def test_call_keeps_float_dtype():
    layer = GlobalAveragePooling2D()
    x = Tensor(np.array([[[[1, 2], [3, 4]]]], dtype=np.float32))
    out = layer(x)

    assert out.dtype == x.dtype
    np.testing.assert_array_equal(out.data, [[2.5]])

def test_name_property():
    layer = GlobalAveragePooling2D(name="gap_layer")

    assert layer.name == "gap_layer"
