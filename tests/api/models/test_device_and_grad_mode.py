import numpy as np
import pytest

from depthml import (
    BatchNormalization, Embedding, GRU, LayerNorm, Linear, MultiheadAttention,
    Sequential, SGD, Tensor, no_grad,
)

def _cuda():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    return cp

@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_sequence_model_tracks_only_with_grad_enabled(device):
    xp = _cuda() if device == "cuda" else np
    model = Sequential(
        Embedding(8, 4),
        LayerNorm(4),
        MultiheadAttention(4, 2),
        GRU(3, return_sequences=False),
        Linear(2),
        device=device,
    )
    model.build((3,))
    x = Tensor([[1, 2, 3], [2, 4, 1]], device=device)

    tracked = model(x)
    with no_grad():
        output = model(x)

    assert output.shape == (2, 2)
    assert not output.requires_grad
    assert not output.prev and output.grad_fn is None
    xp.testing.assert_allclose(output.data, tracked.data)
    assert model.training

    tracked.sum().backward()

    assert all(param.requires_grad and param.grad is not None for _, param in model.parameters())
    assert model(x).requires_grad

def test_model_to_keeps_parameters_gradients_and_buffers():
    cp = _cuda()
    norm = BatchNormalization()
    child = Sequential(norm, Linear(1))
    model = Sequential(child)
    model.build((2,))
    x = Tensor([[1., 2.], [2., 4.]])
    model(x).sum().backward()

    params = dict(model.parameters())
    values = {name: param.data.copy() for name, param in params.items()}
    grads = {name: param.grad.copy() for name, param in params.items()}
    stats = (norm.moving_mean, norm.moving_variance)
    state = model.state_dict()
    optim = SGD(model.parameters(), learning_rate=0.1)

    assert model.to("cuda") is model
    assert child.device == model.device == "cuda"
    assert norm.moving_mean is stats[0] and norm.moving_variance is stats[1]
    assert all(stat.device == "cuda" for stat in stats)
    for name, param in model.parameters():
        assert param is params[name] and param.device == "cuda"
        np.testing.assert_array_equal(cp.asnumpy(param.grad), grads[name])

    assert model.to("cpu") is model
    assert child.device == model.device == "cpu"
    assert all(stat.device == "cpu" for stat in stats)
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

    optim.step()
    for name, param in model.parameters():
        assert param is params[name] and param.device == "cpu"
        np.testing.assert_allclose(param.data, values[name] - 0.1*grads[name])

@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_model_to_sets_device_before_build(device):
    if device == "cuda":
        _cuda()

    child = Sequential(Linear(1))
    model = Sequential(child)

    assert model.to(device) is model
    assert model.device == child.device == device
    assert not model.built and not child.built

    model.build((2,))

    assert all(param.device == device for _, param in model.parameters())

def test_model_to_rejects_invalid_device():
    model = Sequential(Linear(1))
    with pytest.raises(ValueError, match="device"):
        model.to("gpu")

    assert model.device == "cpu"
