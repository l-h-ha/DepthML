import numpy as np
import pytest

import depthml as dml

def _cpu(tensor):
    return tensor.data if tensor.device == "cpu" else tensor.data.get()

def _assert_state(model, restored):
    state = model.state_dict()
    loaded = restored.state_dict()
    assert loaded.keys() == state.keys()
    for name, value in state.items():
        assert loaded[name].dtype == value.dtype
        np.testing.assert_array_equal(loaded[name], value)

@pytest.mark.parametrize("source, target", [("cpu", "cpu"), ("cpu", "cuda"), ("cuda", "cpu")])
def test_saved_gru_loads_on_the_requested_device(tmp_path, source, target):
    if "cuda" in (source, target):
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA is unavailable.")

    model = dml.Sequential(dml.GRU(5, return_sequences=False), dml.Linear(1), name="forecast", device=source)
    model.build((4, 1))
    model.eval()

    path = tmp_path / "forecast.npz"
    dml.save_model(path, model)
    restored = dml.load_model(path) if target == "cpu" else dml.load_model(path, device=target)
    x = np.arange(8, dtype=np.float32).reshape(2, 4, 1) / 8

    assert restored.built and restored.name == "forecast"
    assert restored.device == target
    assert all(weight.device == target for _, weight in restored.parameters())
    assert all(not layer.training for _, layer in restored.named_modules())
    _assert_state(model, restored)

    with dml.no_grad():
        expected = _cpu(model(dml.Tensor(x, device=source)))
        actual = _cpu(restored(dml.Tensor(x, device=target)))

    assert actual.shape == (2, 1)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)

def test_saved_cnn_keeps_nested_settings_and_running_stats(tmp_path):
    norm = dml.BatchNormalization(axis=1, momentum=0.6, epsilon=0.03)
    block = dml.Sequential(norm, dml.LeakyReLU(alpha=0.2, name="activation"), name="features")
    model = dml.Sequential(
        dml.Conv2d(3, 3, stride=2, padding=1),
        block,
        dml.MaxPooling2D(2, stride=1),
        dml.Flatten(),
        dml.Linear(2),
    )
    model.build((2, 5, 5))
    x = dml.Tensor(np.linspace(-1, 2, 100).reshape(2, 2, 5, 5))
    with dml.no_grad():
        model(x)

    model.eval()
    block.train()

    path = tmp_path / "cnn.npz"
    dml.save_model(path, model)
    restored = dml.load_model(path)

    assert not restored.training
    assert restored[1].training and restored[1].name == "features"
    assert restored[1][1].name == "activation"
    assert restored[1][1].alpha == 0.2
    assert restored[1][0].momentum == 0.6 and restored[1][0].epsilon == 0.03
    assert dict(restored.named_buffers()).keys() == dict(model.named_buffers()).keys()
    _assert_state(model, restored)

    with dml.no_grad():
        np.testing.assert_allclose(restored(x).data, model(x).data, rtol=1e-6, atol=1e-7)

def test_saved_transformer_keeps_encoder_settings(tmp_path):
    encoder = dml.TransformerEncoderLayer(4, 2, dim_feedforward=7, dropout=0.35, norm_first=True)
    encoder.norm1.eps = 0.04
    model = dml.Sequential(dml.Embedding(8, 4, padding_idx=0), encoder, dml.Linear(8))
    model.build((3,))
    model.eval()

    path = tmp_path / "transformer.npz"
    dml.save_model(path, model)
    restored = dml.load_model(path)
    x = dml.Tensor([[5, 2, 0], [1, 3, 4]])
    kwargs = {"key_padding_mask": x.data == 0, "is_causal": True}

    assert restored[0].padding_idx == 0
    assert restored[1].norm_first and restored[1].norm1.eps == 0.04
    assert restored[1].dropout.rate == 0.35
    with dml.no_grad():
        np.testing.assert_allclose(restored(x, **kwargs).data, model(x, **kwargs).data, rtol=1e-6, atol=1e-7)

def test_saved_model_keeps_shared_layers(tmp_path):
    linear = dml.Linear(3)
    block = dml.Sequential(linear, dml.Tanh())
    model = dml.Sequential(block, linear, block)
    model.build((3,))

    path = tmp_path / "shared.npz"
    dml.save_model(path, model)
    restored = dml.load_model(path)

    assert restored[0] is restored[2]
    assert restored[0][0] is restored[1]
    assert len(list(restored.parameters())) == 2
    _assert_state(model, restored)

def test_saved_model_keeps_tied_frozen_weights_and_registered_buffers(tmp_path):
    first = dml.Linear(2)
    second = dml.Linear(2)
    model = dml.Sequential(first, second)
    model.build((2,))
    weight = dml.Tensor(np.array([[2., -1.], [0.5, 3.]], dtype=np.float64))
    first.w = second.w = weight
    second.register_buffer("count", dml.Tensor(np.array(7, dtype=np.int64)))

    path = tmp_path / "tied.npz"
    dml.save_model(path, model)
    restored = dml.load_model(path)

    assert restored[0].w is restored[1].w
    assert restored[0].w.dtype == np.float64 and not restored[0].w.requires_grad
    assert restored[0].b.requires_grad and restored[1].b.requires_grad
    assert dict(restored.named_buffers())["layers.1.count"] is restored[1].count
    _assert_state(model, restored)

    x = dml.Tensor([[0.5, 2.]])
    with dml.no_grad():
        np.testing.assert_array_equal(restored(x).data, model(x).data)

def test_save_model_rejects_an_unbuilt_model(tmp_path):
    with pytest.raises(ValueError, match="[Bb]uild"):
        dml.save_model(tmp_path / "unbuilt.npz", dml.Sequential(dml.Linear(2)))

def test_save_model_rejects_custom_layer_without_replacing_file(tmp_path):
    class CustomLinear(dml.Linear):
        pass

    model = dml.Sequential(dml.Linear(2))
    model.build((2,))
    path = tmp_path / "model.npz"
    dml.save_model(path, model)
    before = path.read_bytes()

    custom = dml.Sequential(CustomLinear(2))
    custom.build((2,))
    with pytest.raises(TypeError):
        dml.save_model(path, custom)

    assert path.read_bytes() == before

def test_load_model_rejects_invalid_metadata(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, metadata=np.array("{"))

    with pytest.raises(ValueError):
        dml.load_model(path)
