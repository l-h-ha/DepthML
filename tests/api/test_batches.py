import numpy as np
import pytest
from depthtensor import Tensor

from depthml import batches

def test_batches_keep_rows_and_dtypes():
    x = np.arange(10, dtype=np.float32).reshape(5, 2)
    y = Tensor(np.arange(5, dtype=np.int32))

    groups = list(batches(x, y, batch_size=np.int64(2)))

    assert [a.shape for a, _ in groups] == [(2, 2), (2, 2), (1, 2)]
    assert all(a.dtype == x.dtype and b.dtype == y.dtype for a, b in groups)
    np.testing.assert_array_equal(np.concatenate([a.data for a, _ in groups]), x)
    np.testing.assert_array_equal(np.concatenate([b.data for _, b in groups]), y.data)

def test_batches_seed_keeps_arrays_aligned():
    rows = np.arange(15)

    def shuffled():
        groups = list(batches(rows, rows + 100, batch_size=4, shuffle=True, seed=10))
        for x, y in groups:
            np.testing.assert_array_equal(y.data, x.data + 100)

        return np.concatenate([x.data for x, _ in groups])

    order = shuffled()

    np.testing.assert_array_equal(order, shuffled())
    np.testing.assert_array_equal(np.sort(order), rows)
    assert not np.array_equal(order, rows)

def test_batches_drop_last():
    groups = list(batches([0, 1, 2], batch_size=2, drop_last=True))

    assert len(groups) == 1
    np.testing.assert_array_equal(groups[0][0].data, [0, 1])
    assert list(batches([], batch_size=2)) == []
    assert list(batches([1], batch_size=2, drop_last=True)) == []

def test_batches_from_tensor_are_detached():
    x = Tensor([0.0, 1.0], requires_grad=True)
    (batch,) = next(batches(x, batch_size=1))

    assert not batch.requires_grad
    assert batch.device == x.device

@pytest.mark.parametrize(
    ("arrays", "batch_size", "message"),
    [
        ((), 2, "at least one array"),
        (([1, 2],), 0, "positive integer"),
        (([1, 2],), 1.5, "positive integer"),
        (([1, 2],), True, "positive integer"),
        ((1,), 2, "batch axis"),
        (([0, 1], [2]), 2, "same number of rows"),
    ],
)
def test_batches_reject_invalid_inputs(arrays, batch_size, message):
    with pytest.raises(ValueError, match=message):
        list(batches(*arrays, batch_size=batch_size))

@pytest.mark.parametrize(("rows", "drop_last"), [([], False), ([0, 1], True), ([0, 1], False)])
def test_batches_reject_invalid_device(rows, drop_last):
    groups = batches(rows, batch_size=3, drop_last=drop_last, device="bad")

    with pytest.raises(ValueError, match="device must be 'cpu' or 'cuda'"):
        next(groups)

def test_batches_place_tensors_on_cuda():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    rows = np.arange(8)
    gpu_rows = cp.asarray(rows + 10)
    (x, y) = next(batches(rows, gpu_rows, batch_size=4, shuffle=True, seed=10, device="cuda"))

    assert x.device == y.device == "cuda"
    np.testing.assert_array_equal(cp.asnumpy(y.data), cp.asnumpy(x.data) + 10)

    (cpu_batch,) = next(batches(gpu_rows, batch_size=2, device="cpu"))
    (gpu_batch,) = next(batches(gpu_rows, batch_size=2))

    assert cpu_batch.device == "cpu"
    assert gpu_batch.device == "cuda"
    np.testing.assert_array_equal(cpu_batch.data, [10, 11])
