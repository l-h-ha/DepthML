import numpy as np
import pytest

from depthtensor import Tensor
from depthml import Linear, Sequential, SGD
from depthml.layers.recurrent import GRU, LSTM, RNN

def _numpy_result(layer_type, x, weight_ih, weight_hh, bias_ih, bias_hh, h, c=None):
    def sigmoid(a):
        return 1 / (1 + np.exp(-a))

    outputs = []
    for step in range(x.shape[1]):
        a = x[:, step] @ weight_ih + bias_ih
        b = h @ weight_hh + bias_hh
        if layer_type is RNN:
            h = np.tanh(a + b)
        elif layer_type is GRU:
            ar, az, an = np.split(a, 3, axis=-1)
            br, bz, bn = np.split(b, 3, axis=-1)
            r, z = sigmoid(ar + br), sigmoid(az + bz)
            h = (1 - z)*np.tanh(an + r*bn) + z*h
        else:
            i, f, g, o = np.split(a + b, 4, axis=-1)
            c = sigmoid(f)*c + sigmoid(i)*np.tanh(g)
            h = sigmoid(o)*np.tanh(c)

        outputs.append(h)

    return np.stack(outputs, axis=1), (h, c) if c is not None else (h,)

@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not pytest.importorskip("cupy").cuda.is_available():
        pytest.skip("CUDA device unavailable")

    return request.param

def _cpu(value, device):
    return value if device == "cpu" else value.get()

@pytest.mark.parametrize("layer_type", [RNN, GRU, LSTM])
def test_sequence_forward_and_gradients(layer_type, device):
    rng = np.random.default_rng(10)
    layer = layer_type(2)
    layer.build((3, 3), device)

    x = Tensor(rng.normal(size=(2, 3, 3)), device=device, requires_grad=True)
    parameters = [layer.weight_ih, layer.weight_hh, layer.bias_ih, layer.bias_hh]
    for parameter in parameters:
        data = rng.normal(scale=0.3, size=parameter.shape).astype(parameter.dtype)
        parameter.data[...] = Tensor(data, device=device).data

    states = tuple(
        Tensor(rng.normal(size=(2, 2)), device=device, requires_grad=True)
        for _ in range(2 if layer_type is LSTM else 1)
    )
    out, final = layer(x, states if layer_type is LSTM else states[0], return_state=True)
    finals = final if layer_type is LSTM else (final,)

    operands = [x, *parameters, *states]
    values = [_cpu(operand.data, device).astype(np.float64) for operand in operands]
    expected, final_expected = _numpy_result(layer_type, *values)

    np.testing.assert_allclose(_cpu(out.data, device), expected, atol=1e-12)
    for actual, reference in zip(finals, final_expected):
        np.testing.assert_allclose(_cpu(actual.data, device), reference, atol=1e-12)

    cotangents = [rng.normal(size=result.shape) for result in (out, *finals)]
    loss = sum(
        (result*Tensor(cotangent, device=device)).sum()
        for result, cotangent in zip((out, *finals), cotangents)
    )
    loss.backward()

    def reference_loss(args):
        sequence, state = _numpy_result(layer_type, *args)
        return sum(np.sum(result*seed) for result, seed in zip((sequence, *state), cotangents))

    for i, (operand, value) in enumerate(zip(operands, values)):
        direction = rng.normal(size=value.shape)
        plus, minus = values.copy(), values.copy()
        plus[i], minus[i] = value + 1e-5*direction, value - 1e-5*direction
        numerical = (reference_loss(plus) - reference_loss(minus)) / 2e-5
        actual = np.sum(_cpu(operand.grad, device)*direction)
        np.testing.assert_allclose(actual, numerical, rtol=3e-5, atol=1e-7)

def test_sequential_training_and_state_round_trip():
    def build():
        model = Sequential(RNN(3), GRU(2), LSTM(4, return_sequences=False), Linear(1))
        model.build((4, 2))
        return model

    model = build()
    x = Tensor(np.ones((2, 4, 2), dtype=np.float32))
    y = model(x)

    assert y.shape == (2, 1)
    assert y.dtype == np.float32
    assert model.compute_output_shape((7, 2)) == (1,)

    y.sum().backward()

    assert len(list(model.parameters())) == 14
    assert all(parameter.grad is not None for _, parameter in model.parameters())
    optimizer = SGD(model.parameters(), learning_rate=0.1)
    optimizer.step()

    restored = build()
    restored.load_state_dict(model.state_dict())

    np.testing.assert_array_equal(model(x).data, restored(x).data)

def test_last_output_and_state_validation():
    layer = LSTM(2, return_sequences=False)
    x = Tensor(np.zeros((3, 4, 5), dtype=np.float32))
    with pytest.raises(AttributeError, match="Build LSTM"):
        layer(x)

    with pytest.raises(ValueError, match="positive sizes"):
        layer.build((0, 5))

    layer.build((4, 5))
    out, (hidden, cell) = layer(x, return_state=True)

    assert out is hidden
    assert out.shape == cell.shape == (3, 2)

    with pytest.raises(TypeError, match="hidden, cell"):
        layer(x, hidden)

    with pytest.raises(ValueError, match="shape"):
        layer(x, (hidden, Tensor(np.zeros((3, 1), dtype=np.float32))))

    with pytest.raises(ValueError, match="Input features"):
        layer.compute_output_shape((4, 3))
