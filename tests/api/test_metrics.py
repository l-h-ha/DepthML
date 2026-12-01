import numpy as np
import pytest
from depthtensor import Tensor

from depthml.metrics import accuracy, mae, mse

@pytest.fixture(params=("cpu", "cuda"))
def device(request):
    if request.param == "cuda":
        cp = pytest.importorskip("cupy")
        if not cp.cuda.is_available():
            pytest.skip("CUDA is unavailable.")

    return request.param

def test_accuracy_skips_padding_and_accepts_labels(device):
    labels = Tensor([[1, 0, -100], [0, 1, -100]], device=device)
    logits = Tensor([
        [[0., 1.], [2., 1.], [-1., 5.]],
        [[1., 2.], [3., 5.], [0., 2.]],
    ], device=device, requires_grad=True)

    assert accuracy(labels, logits, ignore_index=-100) == 0.75
    assert accuracy(labels.data, logits.data.argmax(axis=-1), ignore_index=-100) == 0.75
    assert logits.requires_grad and logits.grad is None

def test_accuracy_compares_mixed_integer_types_exactly(device):
    labels = Tensor([2**63 - 2, -1, 7], dtype="int64", device=device)
    predictions = Tensor([2**63 - 1, 2**64 - 1, 7], dtype="uint64", device=device)

    assert accuracy(labels, predictions) == pytest.approx(1 / 3)

def test_error_metrics_return_float_without_tracking(device):
    targets = Tensor([1., 4.], dtype="float16", device=device)
    predictions = Tensor([2., 2.], dtype="float16", device=device, requires_grad=True)

    assert mae(targets, predictions) == 1.5
    assert mse(targets, predictions) == 2.5
    assert isinstance(mse(targets.data, predictions.data), float)
    assert predictions.requires_grad and predictions.grad is None

def test_error_metrics_keep_small_differences_between_large_integers(device):
    targets = Tensor([2**63 - 2], dtype="int64", device=device)
    predictions = Tensor([2**63 - 1], dtype="uint64", device=device)

    assert mae(targets, predictions) == 1.0
    assert mse(targets, predictions) == 1.0

def test_metrics_reject_wrong_shapes_and_empty_inputs():
    with pytest.raises(ValueError, match="target shape"):
        accuracy([0, 1], [[1., 0.]])
    with pytest.raises(ValueError, match="at least one label"):
        accuracy([-100, -100], [0, 0], ignore_index=-100)
    with pytest.raises(ValueError, match="at least one label"):
        accuracy([], [])
    with pytest.raises(ValueError, match="same shape"):
        mse([1., 2.], [[1.], [2.]])
    with pytest.raises(ValueError, match="at least one value"):
        mae([], [])

def test_metrics_accept_cpu_arrays_and_lists():
    assert accuracy(np.array([True, False]), [True, True]) == 0.5
    assert mae([1., 4.], np.array([2., 2.])) == 1.5

def test_metrics_reject_mixed_devices():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    with pytest.raises(ValueError, match="same device"):
        accuracy(np.array([1]), cp.array([1]))
