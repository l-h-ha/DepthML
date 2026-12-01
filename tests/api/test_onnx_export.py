import numpy as np
import pytest

import depthml as dml

@pytest.fixture
def runtime():
    pytest.importorskip("onnx")
    return pytest.importorskip("onnxruntime")

def _session(runtime, path):
    options = runtime.SessionOptions()
    options.intra_op_num_threads = 1
    return runtime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

def _assert_predictions(model, session, x):
    with dml.no_grad():
        expected = model(dml.Tensor(x)).data

    actual, = session.run(None, {session.get_inputs()[0].name: x})
    assert actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)

def test_onnx_runtime_matches_trained_mlp(tmp_path, runtime):
    rng = np.random.default_rng(42)
    model = dml.Sequential(dml.Linear(5), dml.ReLU(), dml.Linear(2))
    model.build((3,))
    for _, param in model.parameters():
        param.data[...] = rng.normal(0, 0.2, size=param.shape).astype(np.float32)

    x = dml.Tensor(rng.standard_normal((12, 3), dtype=np.float32))
    y = dml.Tensor(x.data[:, :2]*np.float32(0.7) + np.float32(0.4))
    loss_fn = dml.MeanSquaredError()
    optimizer = dml.SGD(model.parameters(), learning_rate=0.1)
    with dml.no_grad():
        before = loss_fn(y, model(x)).item()

    for _ in range(12):
        optimizer.zero_grad()
        loss_fn(y, model(x)).backward()
        optimizer.step()

    model.eval()
    with dml.no_grad():
        assert loss_fn(y, model(x)).item() < before

    path = tmp_path / "mlp.onnx"
    dml.export_onnx(path, model)
    session = _session(runtime, path)
    for n in (1, 4):
        _assert_predictions(model, session, rng.standard_normal((n, 3), dtype=np.float32))

def test_onnx_exports_nested_layers_in_inference_mode(tmp_path, runtime):
    dropout = dml.Dropout(1.0)
    inner = dml.Sequential(dml.Linear(4), dropout)
    model = dml.Sequential(inner, dml.Flatten(), dml.Linear(1))
    model.build((2, 3))

    path = tmp_path / "nested.onnx"
    dml.export_onnx(path, model)

    assert model.training and inner.training and dropout.training

    model.eval()
    x = np.arange(18, dtype=np.float32).reshape(3, 2, 3) / 18

    _assert_predictions(model, _session(runtime, path), x)

def test_onnx_matches_activation_settings(tmp_path, runtime):
    model = dml.Sequential(
        dml.LeakyReLU(0.2), dml.ELU(1.4), dml.Sigmoid(), dml.Tanh(), dml.Softmax(axis=1),
    )
    model.build((3, 2))
    model.eval()

    path = tmp_path / "activations.onnx"
    dml.export_onnx(path, model)
    x = np.linspace(-5, 2, 24, dtype=np.float32).reshape(4, 3, 2)

    _assert_predictions(model, _session(runtime, path), x)

def test_onnx_matches_cnn_with_zero_padded_pooling(tmp_path, runtime):
    conv = dml.Conv2d(2, kernel_size=2, stride=2, padding=1)
    model = dml.Sequential(conv, dml.MaxPooling2D(2, padding=1), dml.GlobalAveragePooling2D())
    model.build((1, 4, 5))
    conv.w.data[...] = np.linspace(0.05, 0.3, 8, dtype=np.float32).reshape(conv.w.shape)
    conv.b.data[...] = [-0.1, -0.2]
    model.eval()

    path = tmp_path / "cnn.onnx"
    dml.export_onnx(path, model)
    x = -np.arange(1, 41, dtype=np.float32).reshape(2, 1, 4, 5) / 20

    _assert_predictions(model, _session(runtime, path), x)

def test_onnx_rejects_an_unbuilt_model(tmp_path):
    pytest.importorskip("onnx")
    path = tmp_path / "unbuilt.onnx"
    with pytest.raises(ValueError, match="[Bb]uild"):
        dml.export_onnx(path, dml.Sequential(dml.Linear(2)))

    assert not path.exists()

def test_onnx_rejects_custom_layer_without_replacing_file(tmp_path):
    pytest.importorskip("onnx")

    class CustomLinear(dml.Linear):
        pass

    model = dml.Sequential(CustomLinear(2))
    model.build((2,))
    path = tmp_path / "existing.onnx"
    path.write_bytes(b"existing model")
    with pytest.raises(TypeError, match="CustomLinear"):
        dml.export_onnx(path, model)

    assert path.read_bytes() == b"existing model"

def test_onnx_rejects_non_float32_weights(tmp_path):
    pytest.importorskip("onnx")
    model = dml.Sequential(dml.Linear(2))
    model.build((2,))
    model[0].w.data = model[0].w.data.astype(np.float64)
    path = tmp_path / "double.onnx"

    with pytest.raises(ValueError, match="float32"):
        dml.export_onnx(path, model)

    assert not path.exists()
