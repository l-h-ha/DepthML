import numpy as np
import pytest

from depthml import CrossEntropyLoss, Reduction, Sequential, Tensor, no_grad

def _xp(device):
    if device == "cpu":
        return np

    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    return cp

@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("reduction", tuple(Reduction))
def test_cross_entropy_values_and_gradients(device, reduction):
    xp = _xp(device)
    targets = np.array([[2, -100], [0, 1]])
    logits = np.array([[[2., 1., 0.], [np.nan, np.inf, -np.inf]], [[0., 1., 0.], [0., 0., 1.]]])
    valid = targets != -100
    rows = np.arange(3)
    labels = Tensor(targets, device=device)
    pred = Tensor(logits, device=device, requires_grad=True)
    loss = CrossEntropyLoss(reduction, ignore_index=-100)(labels, pred)

    prob = np.exp(logits[valid])
    prob /= prob.sum(axis=-1, keepdims=True)
    values = -np.log(prob[rows, targets[valid]])
    prob[rows, targets[valid]] -= 1
    expected_grad = np.zeros_like(logits)
    if reduction == Reduction.NONE:
        expected = np.zeros(targets.shape)
        expected[valid] = values
        seed = np.array([[1., np.nan], [2., -3.]])
        loss.backward(xp.asarray(seed))
        expected_grad[valid] = prob * seed[valid, None]
    elif reduction == Reduction.SUM:
        expected = values.sum()
        loss.backward()
        expected_grad[valid] = prob
    else:
        expected = values.mean()
        loss.backward()
        expected_grad[valid] = prob / 3

    xp.testing.assert_allclose(loss.data, xp.asarray(expected))
    xp.testing.assert_allclose(pred.grad, xp.asarray(expected_grad))

@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_cross_entropy_ignores_empty_labels_and_uses_no_grad(device):
    xp = _xp(device)
    loss_fn = CrossEntropyLoss(ignore_index=-1)
    for values in ([], [-1, -1]):
        labels = Tensor(values, dtype="int64", device=device)
        logits = Tensor(np.full((len(values), 3), np.nan), device=device, requires_grad=True)
        loss = loss_fn(labels, logits)
        assert loss.item() == 0
        loss.backward()
        xp.testing.assert_array_equal(logits.grad, xp.zeros(logits.shape))

    x = Tensor([1000., -1000.], dtype="float16", device=device, requires_grad=True)
    y = Tensor(1, device=device)
    with no_grad():
        loss = loss_fn(y, x)

    assert loss.dtype == x.dtype and loss.item() == 2000
    assert not loss.requires_grad and not loss.prev

@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_cross_entropy_checks_labels_before_indexing(device):
    _xp(device)
    pred = Tensor([[1., 2.]], device=device, requires_grad=True)
    loss_fn = CrossEntropyLoss()
    for value in (-1, 2, np.uint64(2**64 - 1)):
        with pytest.raises(ValueError, match="out of range"):
            loss_fn(Tensor([value], device=device), pred)

    with pytest.raises(TypeError, match="integers"):
        loss_fn(Tensor([0.], device=device), pred)

    with pytest.raises(ValueError, match="class axis"):
        loss_fn(Tensor([[0]], device=device), pred)

    labels = Tensor([0], device=device)
    loss = loss_fn(labels, pred)
    labels[0] = 1
    with pytest.raises(RuntimeError, match="modified"):
        loss.backward()

def test_evaluate_weights_batches_by_valid_labels():
    loss_fn = CrossEntropyLoss(ignore_index=-1)
    logits1 = Tensor([[[2., 0.], [0., 0.], [0., 0.]]])
    labels1 = Tensor([[0, -1, -1]])
    logits2 = Tensor([[[2., 0.], [2., 0.]]])
    labels2 = Tensor([[1, 1]])
    empty = (Tensor([[[np.nan, np.nan]]]), Tensor([[-1]]))
    data = [empty, (logits1, labels1), empty, (logits2, labels2)]
    expected = (loss_fn(labels1, logits1).item() + 2*loss_fn(labels2, logits2).item()) / 3

    assert Sequential().evaluate(data, loss_fn) == pytest.approx(expected)
