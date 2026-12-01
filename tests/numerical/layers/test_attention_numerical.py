import numpy as np
import pytest

from depthtensor import Tensor
from depthml.layers.attention import MultiheadAttention
from depthml.models import Sequential

@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA is unavailable.")

    return request.param

def _numpy(data, device):
    return data if device == "cpu" else data.get()

def test_cross_attention_matches_numpy(device):
    rng = np.random.default_rng(11)
    arrays = [
        rng.normal(size=shape).astype(np.float32)
        for shape in ((2, 4, 3), (2, 5, 4), (2, 5, 4), (4, 3, 5))
    ]
    query, key, value, mask = arrays
    seed = rng.normal(size=(2, 3, 4)).astype(np.float32)

    layer = MultiheadAttention(4, 2)
    layer.build((3, 4), device)
    state = {
        name: rng.normal(scale=0.5, size=array.shape).astype(np.float32)
        for name, array in layer.state_dict().items()
    }
    layer.load_state_dict(state)

    def reference(query, key, value, mask, state):
        def project(data, name):
            projected = data @ state[f"{name}_weight"] + state[f"{name}_bias"]
            return projected.reshape(2, -1, 2, 2).transpose(0, 2, 1, 3)

        q, k, v = (project(data, name) for data, name in zip((query, key, value), "qkv"))
        scores = q @ k.swapaxes(-1, -2) / np.sqrt(2) + mask.reshape(2, 2, 3, 5)
        exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
        weights = exp / exp.sum(axis=-1, keepdims=True)
        combined = (weights @ v).transpose(0, 2, 1, 3).reshape(2, 3, 4)
        return combined @ state["out_weight"] + state["out_bias"]

    tensors = [Tensor(array, device=device, requires_grad=True) for array in arrays]
    result = layer(tensors[0].transpose((0, 2, 1)), *tensors[1:3], attn_mask=tensors[3])
    expected = reference(query.swapaxes(-1, -2), key, value, mask, state)

    np.testing.assert_allclose(_numpy(result.data, device), expected, rtol=1e-5, atol=1e-6)

    result.backward(Tensor(seed, device=device))
    gradients = [_numpy(tensor.grad, device) for tensor in tensors]
    gradients.extend(_numpy(getattr(layer, name).grad, device) for name in state)

    # Check all gradients along one fixed direction per input and parameter.
    args = [*arrays, *state.values()]
    args = [array.astype(np.float64) for array in args]
    for i, gradient in enumerate(gradients):
        direction = rng.normal(size=args[i].shape)
        delta = 1e-5 * direction

        def loss(offset):
            inputs = args.copy()
            inputs[i] = inputs[i] + offset
            q, k, v, m = inputs[:4]
            weights = dict(zip(state, inputs[4:]))
            return (reference(q.swapaxes(-1, -2), k, v, m, weights) * seed).sum()

        expected_grad = (loss(delta) - loss(-delta)) / 2e-5
        np.testing.assert_allclose((gradient * direction).sum(), expected_grad, rtol=1e-4, atol=1e-5)

def test_attention_combines_masks_and_zeros_fully_masked_rows(device):
    layer = MultiheadAttention(2, 2, bias=False)
    layer.build((2, 2), device)
    state = {name: np.eye(2, dtype=np.float32) for name in layer.state_dict()}
    layer.load_state_dict(state)

    query = Tensor(np.zeros((2, 2, 2), dtype=np.float32), device=device, requires_grad=True)
    key = Tensor(np.zeros((2, 3, 2), dtype=np.float32), device=device, requires_grad=True)
    values = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
    value = Tensor(values, device=device, requires_grad=True)

    with np.errstate(invalid="raise"):
        output = layer(
            query, key, value,
            attn_mask=np.array([[-np.inf, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            key_padding_mask=np.array([[False, True, False], [False, False, True]]),
            is_causal=True,
        )
        output.backward()

    expected = np.zeros(query.shape, dtype=np.float32)
    expected[0, 1] = values[0, 0]
    expected[1, 1] = values[1, :2].mean(axis=0)

    np.testing.assert_allclose(_numpy(output.data, device), expected)
    np.testing.assert_array_equal(_numpy(query.grad, device), np.zeros(query.shape))
    np.testing.assert_array_equal(_numpy(key.grad, device), np.zeros(key.shape))
    np.testing.assert_allclose(
        _numpy(value.grad, device), np.broadcast_to([[[1], [0], [0]], [[0.5], [0.5], [0]]], value.shape)
    )

def test_cross_attention_ignores_nonfinite_padding(device):
    layer = MultiheadAttention(2, 2, bias=False)
    layer.build((2, 2), device)
    layer.load_state_dict({name: np.eye(2, dtype=np.float32) for name in layer.state_dict()})
    query = Tensor([[[1., 2.], [2., 1.]]], device=device, requires_grad=True)
    key = Tensor([[[1., 1.], [np.nan, np.inf]]], device=device, requires_grad=True)
    value = Tensor([[[3., 4.], [-np.inf, np.nan]]], device=device, requires_grad=True)

    with np.errstate(invalid="raise"):
        output = layer(query, key, value, key_padding_mask=np.array([[0., -np.inf]]))
        output.backward()

    np.testing.assert_array_equal(_numpy(output.data, device), [[[3., 4.], [3., 4.]]])
    np.testing.assert_array_equal(_numpy(key.grad, device), np.zeros(key.shape))
    np.testing.assert_array_equal(_numpy(value.grad, device), [[[2., 2.], [0., 0.]]])
    for _, parameter in layer.parameters():
        assert np.isfinite(_numpy(parameter.grad, device)).all()

def test_sequential_self_attention_and_validation():
    layer = MultiheadAttention(4, 2)
    model = Sequential(layer)
    x = Tensor(np.ones((2, 3, 4), dtype=np.float32), requires_grad=True)

    with pytest.raises(ValueError, match="divisible"):
        MultiheadAttention(4, 3)
    with pytest.raises(AttributeError, match="Build MultiheadAttention"):
        model(x)
    with pytest.raises(ValueError, match="sample shape"):
        model.build((4,))

    model.build((3, 4))
    y = model(x)
    y.backward()

    assert y.shape == x.shape
    assert x.grad.shape == x.shape
    assert len(model.state_dict()) == 8

    with pytest.raises(ValueError, match="attn_mask must have shape"):
        model(x, attn_mask=np.ones((2, 3), dtype=bool))
    with pytest.raises(ValueError, match="key_padding_mask must have shape"):
        model(x, key_padding_mask=np.ones((3,), dtype=bool))
    with pytest.raises(TypeError, match="boolean or floating-point"):
        model(x, attn_mask=np.ones((3, 3), dtype=np.int64))
