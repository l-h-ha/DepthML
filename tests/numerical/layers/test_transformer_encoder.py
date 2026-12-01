import numpy as np
import pytest

from depthtensor import Tensor
from depthml import CrossEntropyLoss, Sequential, no_grad
from depthml.layers.layer_norm import LayerNorm
from depthml.layers.transformer_encoder import TransformerEncoderLayer

@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA is unavailable.")

    return request.param

def _numpy(data, device):
    return data if device == "cpu" else data.get()

@pytest.mark.parametrize("norm_first", (False, True))
def test_transformer_encoder_masks_and_backward(device, norm_first):
    rng = np.random.default_rng(6)
    data = rng.normal(size=(2, 3, 4)).astype(np.float32)
    mask = np.array([[False, False, True], [False, False, False]])
    changed = data.copy()
    changed[mask] += 100
    x = Tensor(data, device=device, requires_grad=True)
    layer = TransformerEncoderLayer(4, 2, 8, dropout=0, norm_first=norm_first)
    model = Sequential(layer, device=device)
    model.build((3, 4))

    y = model(x, key_padding_mask=mask, is_causal=True)
    seed = Tensor(rng.normal(size=x.shape).astype(np.float32), device=device)
    y.backward(seed)

    assert y.shape == x.shape and y.device == device
    assert np.isfinite(_numpy(x.grad, device)).all()
    for _, parameter in model.parameters():
        assert parameter.grad is not None
        assert np.isfinite(_numpy(parameter.grad, device)).all()

    with no_grad():
        padded = model(Tensor(changed, device=device), key_padding_mask=mask, is_causal=True)
        masked = model(Tensor(changed, device=device), key_padding_mask=mask)
        baseline = model(x, key_padding_mask=mask)

    np.testing.assert_allclose(_numpy(padded.data, device)[~mask], _numpy(y.data, device)[~mask])
    np.testing.assert_allclose(_numpy(masked.data, device)[~mask], _numpy(baseline.data, device)[~mask])
    assert not padded.requires_grad

@pytest.mark.parametrize("norm_first", (False, True))
@pytest.mark.parametrize("additive_mask", (False, True))
def test_transformer_encoder_ignores_nonfinite_padding(device, norm_first, additive_mask):
    data = np.array([[[1., 2., 3., 4.], [np.nan, np.inf, 0.5, -np.inf]]], dtype=np.float32)
    clean = np.where(np.isfinite(data), data, 0)
    mask = np.array([[0., -np.inf]]) if additive_mask else np.array([[False, True]])
    labels = Tensor([[0, -100]], device=device)
    x = Tensor(data, device=device, requires_grad=True)
    layer = TransformerEncoderLayer(4, 2, 8, dropout=0, norm_first=norm_first)
    layer.build((2, 4), device)

    with np.errstate(invalid="raise"):
        result = layer(x, key_padding_mask=mask)
        loss = CrossEntropyLoss(ignore_index=-100)(labels, result)
        loss.backward()

    with no_grad():
        expected = layer(Tensor(clean, device=device), key_padding_mask=mask)

    assert np.isfinite(loss.item())
    np.testing.assert_array_equal(_numpy(result.data, device), _numpy(expected.data, device))
    assert np.isfinite(_numpy(x.grad, device)).all()
    np.testing.assert_array_equal(_numpy(x.grad, device)[0, 1], np.zeros(4))
    for _, parameter in layer.parameters():
        assert np.isfinite(_numpy(parameter.grad, device)).all()

def test_transformer_encoder_uses_parent_training_mode():
    layer = TransformerEncoderLayer(4, 2, 8, dropout=1.0, norm_first=True)
    model = Sequential(layer)
    model.build((3, 4))
    layer.self_attn.out_weight.data.fill(0)
    layer.linear2.w.data.fill(0)
    layer.linear2.b.data.fill(1)
    x = Tensor(np.arange(12, dtype=np.float32).reshape(1, 3, 4))

    model.train()

    np.testing.assert_array_equal(model(x).data, x.data)
    model.eval()

    np.testing.assert_array_equal(model(x).data, x.data + 1)

def test_failed_encoder_build_restores_existing_weights(monkeypatch):
    layer = TransformerEncoderLayer(4, 2, 8)
    layer.build((3, 4), "cpu")
    parameter = layer.self_attn.q_weight

    def fail(*args, **kwargs):
        raise RuntimeError("Build failed.")

    monkeypatch.setattr(layer.dropout, "build", fail)
    with pytest.raises(RuntimeError, match="Build failed"):
        layer.build((3, 4), "cpu")

    assert layer.built and layer.self_attn.built
    assert layer.self_attn.q_weight is parameter

def test_failed_sequential_build_restores_encoder_children():
    layer = TransformerEncoderLayer(4, 2, 8)
    model = Sequential(layer, LayerNorm(2))
    with pytest.raises(ValueError, match="normalized_shape"):
        model.build((3, 4))

    assert not model.built and not layer.built
    assert not layer.self_attn.built and layer.self_attn.q_weight is None
    assert not layer.norm1.built and layer.norm1.weight is None
    assert not layer.linear2.built and layer.linear2.w is None
