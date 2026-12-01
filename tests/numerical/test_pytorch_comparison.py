import numpy as np
import pytest

from depthml import AdamW, Tensor, TransformerEncoderLayer

def _parameter_pairs(layer, reference):
    attn = layer.self_attn
    torch_attn = reference.self_attn
    attention = [
        ((attn.q_weight, attn.k_weight, attn.v_weight), torch_attn.in_proj_weight, True),
        ((attn.q_bias, attn.k_bias, attn.v_bias), torch_attn.in_proj_bias, False),
        ((attn.out_weight,), torch_attn.out_proj.weight, True),
        ((attn.out_bias,), torch_attn.out_proj.bias, False),
    ]
    rest = [
        ((layer.linear1.w,), reference.linear1.weight, True),
        ((layer.linear1.b,), reference.linear1.bias, False),
        ((layer.linear2.w,), reference.linear2.weight, True),
        ((layer.linear2.b,), reference.linear2.bias, False),
        ((layer.norm1.weight,), reference.norm1.weight, False),
        ((layer.norm1.bias,), reference.norm1.bias, False),
        ((layer.norm2.weight,), reference.norm2.weight, False),
        ((layer.norm2.bias,), reference.norm2.bias, False),
    ]
    return attention, rest

def _matched_arrays(pairs, *, gradients=False):
    for tensors, reference, transpose in pairs:
        value = reference.grad if gradients else reference
        for tensor, part in zip(tensors, value.detach().chunk(len(tensors))):
            array = part.numpy()
            yield tensor, array.T if transpose else array

@pytest.mark.parametrize("norm_first", (False, True))
def test_transformer_encoder_and_adamw_match_pytorch(norm_first):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    layer = TransformerEncoderLayer(4, 2, dim_feedforward=7, dropout=0.0, norm_first=norm_first)
    layer.build((3, 4), device="cpu")
    reference = torch.nn.TransformerEncoderLayer(
        4, 2, dim_feedforward=7, dropout=0.0, batch_first=True,
        norm_first=norm_first, dtype=torch.float64,
    )
    attention, rest = _parameter_pairs(layer, reference)
    pairs = attention + rest
    with torch.no_grad():
        for _, param, _ in pairs:
            param.copy_(torch.from_numpy(rng.normal(scale=0.25, size=tuple(param.shape))))

    for tensor, values in _matched_arrays(pairs):
        tensor.data = np.array(values, copy=True, order="C")

    x = rng.normal(size=(2, 3, 4))
    target = rng.normal(size=x.shape)
    padding = np.array([[False, False, True], [False, False, False]])
    causal = np.triu(np.ones((3, 3), dtype=bool), k=1)
    inputs = Tensor(x.copy(), requires_grad=True)
    torch_inputs = torch.tensor(x, requires_grad=True)
    out = layer(inputs, attn_mask=causal, key_padding_mask=padding)
    torch_out = reference(torch_inputs, src_mask=torch.tensor(causal), src_key_padding_mask=torch.tensor(padding))

    np.testing.assert_allclose(out.data, torch_out.detach().numpy(), rtol=1e-9, atol=1e-11)

    ((out - target)**2).mean().backward()
    ((torch_out - torch.tensor(target))**2).mean().backward()

    np.testing.assert_allclose(inputs.grad, torch_inputs.grad.numpy(), rtol=1e-9, atol=1e-11)
    for tensor, expected in _matched_arrays(pairs, gradients=True):
        np.testing.assert_allclose(tensor.grad, expected, rtol=1e-9, atol=1e-11)

    groups = ((attention, 0.004, 0.1), (rest, 0.001, 0.0))
    optimizer = AdamW([
        {
            "params": [tensor for tensors, _, _ in pairs for tensor in tensors],
            "learning_rate": rate,
            "weight_decay": decay,
        }
        for pairs, rate, decay in groups
    ])
    torch_optimizer = torch.optim.AdamW([
        {"params": [param for _, param, _ in pairs], "lr": rate, "weight_decay": decay}
        for pairs, rate, decay in groups
    ], foreach=False)

    optimizer.step()
    torch_optimizer.step()
    for tensor, expected in _matched_arrays(pairs):
        np.testing.assert_allclose(tensor.data, expected, rtol=1e-9, atol=1e-11)
