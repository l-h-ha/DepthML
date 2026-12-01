import numpy as np

from depthtensor import Tensor
from depthml.layers.dropout import Dropout

def test_dropout_compute_output_shape():
    layer = Dropout()
    in_shape = (32, 3, 64, 64)
    out_shape = layer.compute_output_shape(in_shape)

    assert out_shape == in_shape

def test_dropout_build():
    layer = Dropout()

    assert not hasattr(layer, "built") or not layer.built

    layer.build(input_shape=(10, 10), device="cpu")

    assert layer.built is True

def test_dropout_name():
    layer = Dropout(name="custom_drop")

    assert layer.name == "custom_drop"

def test_dropout_samples_mask_with_input_shape(monkeypatch):
    layer = Dropout(rate=0.5, training=True)
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    def sample(shape):
        assert shape == (2, 2)
        return np.array([[0.25, 0.75], [0.75, 0.25]])

    monkeypatch.setattr(np.random, "random", sample)

    np.testing.assert_array_equal(layer(x).data, [[0.0, 4.0], [6.0, 0.0]])
