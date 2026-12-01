import json
from weakref import ref

import numpy as np
import pytest

from depthml import (
    Adam,
    BatchNormalization,
    Linear,
    MeanSquaredError,
    RMSprop,
    SGD,
    Sequential,
    Tensor,
    load_checkpoint,
    save_checkpoint,
)

@pytest.mark.parametrize("optimizer_type", [Adam, RMSprop, SGD])
def test_optimizer_state_resumes_updates(optimizer_type):
    x = Tensor(np.array([2., 3.], dtype=np.float32), requires_grad=True)
    y = Tensor(np.array([4., 5.], dtype=np.float32), requires_grad=True)
    options = {"learning_rate": 0.05, "weight_decay": 0.1}
    if optimizer_type is SGD:
        options["momentum"] = 0.8

    optimizer = optimizer_type([x, y], **options)
    x.grad = np.array([1., -1.], dtype=np.float32)
    optimizer.step()
    y.grad = x.grad.copy()
    optimizer.step()

    a = Tensor(x.data.copy(), requires_grad=True)
    b = Tensor(y.data.copy(), requires_grad=True)
    resumed = optimizer_type([a, b], learning_rate=0.9)
    snapshot = optimizer.state_dict()
    resumed.load_state_dict(snapshot)

    assert resumed.learning_rate == optimizer.learning_rate
    assert resumed.weight_decay == optimizer.weight_decay
    if optimizer_type is Adam:
        assert resumed.t == optimizer.t == 2
        assert resumed._steps[id(a)] == 2
        assert resumed._steps[id(b)] == 1

    for entry in snapshot["parameters"]:
        for buffer in entry["state"].values():
            if isinstance(buffer, np.ndarray):
                buffer.fill(0)

    for param, copy in ((x, a), (y, b)):
        param.grad = np.array([-1., 2.], dtype=np.float32)
        copy.grad = param.grad.copy()

    optimizer.step()
    resumed.step()

    np.testing.assert_array_equal(a.data, x.data)
    np.testing.assert_array_equal(b.data, y.data)

@pytest.mark.parametrize("optimizer_type", [Adam, RMSprop, SGD])
def test_reused_parameter_id_does_not_keep_old_buffers(tmp_path, optimizer_type):
    model = Sequential(Linear(1))
    model.build((1,))
    old = model[0].w
    old.grad = np.full_like(old.data, 3)
    options = {"learning_rate": 0.1}
    if optimizer_type is SGD:
        options["momentum"] = 0.9

    optimizer = optimizer_type([old], **options)
    optimizer.step()

    weight = Tensor(np.ones_like(old.data), requires_grad=True)
    # Simulate Python assigning the old object's ID to the replacement.
    old_id, new_id = id(old), id(weight)
    for name in ("_layouts", *optimizer._buffers, *optimizer._counters):
        cache = getattr(optimizer, name)
        cache[new_id] = cache.pop(old_id)

    model[0].w = weight
    optimizer.parameters[:] = [weight]
    old_ref = ref(old)
    del old

    assert old_ref() is None
    assert optimizer.state_dict()["parameters"][0]["state"] == {}

    path = tmp_path / "replacement.npz"
    save_checkpoint(path, model, optimizer)
    restored = Sequential(Linear(1))
    restored.build((1,))
    restored_weight = restored[0].w
    resumed = optimizer_type([restored_weight])
    load_checkpoint(path, restored, resumed)

    fresh_weight = Tensor(weight.data.copy(), requires_grad=True)
    fresh = optimizer_type([fresh_weight], **options)
    for param, optim in ((weight, optimizer), (restored_weight, resumed), (fresh_weight, fresh)):
        param.grad = np.full_like(param.data, -1)
        optim.step()

    np.testing.assert_array_equal(weight.data, fresh_weight.data)
    np.testing.assert_array_equal(restored_weight.data, fresh_weight.data)

@pytest.mark.parametrize("learning_rate", [0.08, 1, np.float32(0.08), np.float64(0.08), np.int64(1)])
def test_sgd_resume_keeps_learning_rate_type(tmp_path, learning_rate):
    model = Sequential(Linear(100))
    model.build((1,))
    weight = model[0].w
    rng = np.random.default_rng(42)
    weight.data[...] = rng.standard_normal(weight.shape, dtype=np.float32)
    optimizer = SGD([weight], learning_rate=learning_rate, momentum=0.8)
    weight.grad = rng.standard_normal(weight.shape, dtype=np.float32)
    optimizer.step()

    path = tmp_path / "run.npz"
    save_checkpoint(path, model, optimizer)
    model_state = model.state_dict()
    optimizer_state = optimizer.state_dict()
    gradient = rng.standard_normal(weight.shape, dtype=np.float32)
    weight.grad = gradient.copy()
    optimizer.step()

    for load_file in (False, True):
        restored = Sequential(Linear(100))
        restored.build((1,))
        restored_weight = restored[0].w
        resumed = SGD([restored_weight])
        if load_file:
            load_checkpoint(path, restored, resumed)
        else:
            restored.load_state_dict(model_state)
            resumed.load_state_dict(optimizer_state)

        assert type(resumed.learning_rate) is type(learning_rate)
        restored_weight.grad = gradient.copy()
        resumed.step()
        assert restored_weight.data.tobytes() == weight.data.tobytes()

def test_checkpoint_reads_version_1(tmp_path):
    model = Sequential(Linear(1))
    model.build((2,))
    weight = model[0].w
    optimizer = SGD([weight])
    path = tmp_path / "version1.npz"
    weights = np.full((2, 1), 0.5, dtype=weight.dtype)
    bias = np.full(1, 0.25, dtype=model[0].b.dtype)
    velocity = np.full_like(weights, 0.75)
    metadata = {
        "version": 1,
        "model": {"layers.0.b": {"array": "a0"}, "layers.0.w": {"array": "a1"}},
        "optimizer_keys": ["layers.0.w"],
        "optimizer": {
            "type": "SGD",
            "settings": {"learning_rate": 0.08, "momentum": 0.8, "weight_decay": 0.0},
            "parameters": [{
                "shape": [2, 1], "dtype": weight.dtype.str, "state": {"velocities": {"array": "a2"}},
            }],
        },
    }
    np.savez(path, metadata=json.dumps(metadata), a0=bias, a1=weights, a2=velocity)

    load_checkpoint(path, model, optimizer)

    assert type(optimizer.learning_rate) is float
    assert optimizer.learning_rate == 0.08
    np.testing.assert_array_equal(weight.data, weights)
    np.testing.assert_array_equal(model[0].b.data, bias)
    np.testing.assert_array_equal(optimizer.velocities[id(weight)], velocity)

def _build_model(device):
    model = Sequential(BatchNormalization(), Linear(2), device=device)
    model.build((2,))
    return model

def _step(model, optimizer):
    x = Tensor(np.array([[1., 2.], [2., 5.], [3., 3.]], dtype=np.float32), device=model.device)
    y = Tensor(np.array([[1., 0.], [0., 1.], [0., 1.]], dtype=np.float32), device=model.device)

    optimizer.zero_grad()
    loss = MeanSquaredError()(y, model(x))
    loss.backward()
    optimizer.step()

def _assert_state(model, state, *, rtol=0, atol=0):
    actual = model.state_dict()
    assert actual.keys() == state.keys()
    for key, value in actual.items():
        np.testing.assert_allclose(value, state[key], rtol=rtol, atol=atol)

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_checkpoint_resumes_training(tmp_path, device):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA device unavailable.")

    model = _build_model("cpu")
    optimizer = Adam(model.parameters(), learning_rate=0.05)
    _step(model, optimizer)
    _step(model, optimizer)
    path = tmp_path / "run.npz"
    save_checkpoint(path, model, optimizer)

    resumed = _build_model(device)
    resumed_optimizer = Adam(resumed.parameters())
    weights = [param for _, param in resumed.parameters()]
    load_checkpoint(path, resumed, resumed_optimizer)
    for before, (_, after) in zip(weights, resumed.parameters()):
        assert before is after

    _assert_state(resumed, model.state_dict())
    _step(model, optimizer)
    _step(resumed, resumed_optimizer)

    _assert_state(resumed, model.state_dict(), rtol=2e-5, atol=1e-6)

def test_checkpoint_loads_model_without_optimizer(tmp_path):
    model = _build_model("cpu")
    optimizer = Adam(model.parameters())
    _step(model, optimizer)
    path = tmp_path / "weights.npz"
    save_checkpoint(path, model, optimizer)

    restored = _build_model("cpu")
    load_checkpoint(path, restored)

    _assert_state(restored, model.state_dict())

def test_checkpoint_resumes_with_old_alias_keys(tmp_path):
    def build():
        model = Sequential(Linear(1))
        model.build((1,))
        model.register_parameter("gain", Tensor(np.float32(2), requires_grad=True))
        model.cached_gain = model.gain
        return model

    model = build()
    optimizer = SGD(model.parameters(), learning_rate=0.1, momentum=0.9)
    model.gain.grad = np.array(2., dtype=np.float32)
    optimizer.step()
    path = tmp_path / "run.npz"
    save_checkpoint(path, model, optimizer)

    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)

    state = json.loads(arrays["metadata"].item())
    state["model"]["cached_gain"] = state["model"].pop("gain")
    index = state["optimizer_keys"].index("gain")
    state["optimizer_keys"][index] = "cached_gain"
    arrays["metadata"] = np.array(json.dumps(state))
    np.savez(path, **arrays)

    resumed = build()
    resumed_optimizer = SGD(resumed.parameters())
    load_checkpoint(path, resumed, resumed_optimizer)

    _assert_state(resumed, model.state_dict())

    for net, opt in ((model, optimizer), (resumed, resumed_optimizer)):
        net.gain.grad = np.array(1., dtype=np.float32)
        opt.step()

    _assert_state(resumed, model.state_dict())

@pytest.mark.parametrize("mismatch", ["type", "parameter order"])
def test_checkpoint_checks_optimizer_before_restoring_model(tmp_path, mismatch):
    model = Sequential(Linear(2), Linear(2))
    model.build((2,))
    path = tmp_path / "run.npz"
    save_checkpoint(path, model, SGD(model.parameters()))

    restored = Sequential(Linear(2), Linear(2))
    restored.build((2,))
    before = restored.state_dict()
    params = list(restored.parameters())
    if mismatch == "parameter order":
        params[0], params[2] = params[2], params[0]
        optimizer = SGD(params)
    else:
        optimizer = Adam(params)

    with pytest.raises(ValueError, match=mismatch):
        load_checkpoint(path, restored, optimizer)

    _assert_state(restored, before)

def test_failed_checkpoint_save_keeps_previous_file(tmp_path, monkeypatch):
    model = _build_model("cpu")
    path = tmp_path / "weights.npz"
    save_checkpoint(path, model)
    before = path.read_bytes()

    def fail(file, **arrays):
        file.write(b"partial")
        raise OSError("Write failed.")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="Write failed"):
        save_checkpoint(path, model)

    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
