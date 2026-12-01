import numpy as np
import pytest
from depthtensor import Tensor

from depthml.data import DataLoader, TensorDataset, pad_sequence

def test_data_loader_reads_one_batch_at_a_time():
    reads = []

    class Rows:
        def __len__(self):
            return 5

        def __getitem__(self, i):
            reads.append(i)
            return {"x": [i, i + 1], "y": np.int32(i + 10)}

    loader = DataLoader(Rows(), batch_size=2, drop_last=True)

    assert len(loader) == 2 and not reads

    batches = iter(loader)
    first = next(batches)

    assert reads == [0, 1]
    np.testing.assert_array_equal(first["x"].data, [[0, 1], [1, 2]])
    np.testing.assert_array_equal(first["y"].data, [10, 11])
    assert first["y"].dtype == np.int32

    assert len(list(batches)) == 1
    assert reads == [0, 1, 2, 3]

def test_tensor_dataset_and_seeded_loader_keep_fields_aligned():
    rows = np.arange(9, dtype=np.float32)
    dataset = TensorDataset(Tensor(rows, requires_grad=True), rows.astype(np.int32) + 10)
    x, y = dataset[2]

    assert x.item() == 2 and y.item() == 12
    assert not x.requires_grad

    def collect(loader):
        x, y = zip(*loader)
        values = np.concatenate([batch.data for batch in x])
        labels = np.concatenate([batch.data for batch in y])
        np.testing.assert_array_equal(values + 10, labels)
        assert all(batch.dtype == np.float32 and not batch.requires_grad for batch in x)
        return values

    first = DataLoader(dataset, batch_size=4, shuffle=True, seed=4)
    second = DataLoader(dataset, batch_size=4, shuffle=True, seed=4)

    assert len(first) == 3
    epoch_1 = collect(first)
    epoch_2 = collect(first)

    np.testing.assert_array_equal(epoch_1, collect(second))
    np.testing.assert_array_equal(epoch_2, collect(second))
    assert not np.array_equal(epoch_1, epoch_2)

def test_pad_sequence_marks_padding_by_length():
    data, mask = pad_sequence([[], [1, 0], [2]])

    assert data.dtype.kind == "i" and mask.dtype == np.bool_
    np.testing.assert_array_equal(data.data, [[0, 0], [1, 0], [2, 0]])
    np.testing.assert_array_equal(mask.data, [[True, True], [False, False], [False, True]])

    sequence = Tensor(np.ones((1, 2), dtype=np.float32), requires_grad=True)
    empty = np.empty((0, 2), dtype=np.float32)
    data, mask = pad_sequence([sequence, empty], padding_value=-2)

    assert data.dtype == sequence.dtype and not data.requires_grad
    np.testing.assert_array_equal(data.data, [[[1, 1]], [[-2, -2]]])
    np.testing.assert_array_equal(mask.data, [[False], [True]])

    data, mask = pad_sequence([empty, empty])

    assert data.shape == (2, 0, 2) and mask.shape == (2, 0)

def test_data_loader_passes_samples_to_custom_collate():
    loader = DataLoader([[1, 2], [3], []], batch_size=2, collate_fn=pad_sequence)
    (data, mask), (last, last_mask) = loader

    np.testing.assert_array_equal(data.data, [[1, 2], [3, 0]])
    np.testing.assert_array_equal(mask.data, [[False, False], [False, True]])
    assert last.shape == last_mask.shape == (1, 0)

def test_data_loader_and_padding_move_batches():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA is unavailable.")

    dataset = TensorDataset(cp.arange(6, dtype=cp.float32).reshape(3, 2))
    gpu, = next(iter(DataLoader(dataset, 2)))
    cpu, = next(iter(DataLoader(dataset, 2, device="cpu")))

    assert gpu.device == "cuda" and cpu.device == "cpu"
    np.testing.assert_array_equal(cpu.data, [[0, 1], [2, 3]])
    cp.testing.assert_array_equal(gpu.data, cpu.data)

    loader = DataLoader([[1, 2], [3]], 2, collate_fn=pad_sequence, device="cuda")
    data, mask = next(iter(loader))

    assert data.device == mask.device == "cuda"
    cp.testing.assert_array_equal(data.data, [[1, 2], [3, 0]])
    cp.testing.assert_array_equal(mask.data, [[False, False], [False, True]])

    data, mask = pad_sequence([cp.array([2]), cp.array([3, 4])], device="cpu")

    assert data.device == mask.device == "cpu"
    np.testing.assert_array_equal(data.data, [[2, 0], [3, 4]])
    np.testing.assert_array_equal(mask.data, [[False, True], [False, False]])

def test_data_loader_and_padding_reject_bad_inputs():
    with pytest.raises(ValueError, match="positive integer"):
        DataLoader([], batch_size=0)

    with pytest.raises(ValueError, match="device"):
        DataLoader([], device="gpu")

    with pytest.raises(ValueError, match="same number of rows"):
        TensorDataset([1], [1, 2])

    with pytest.raises(ValueError, match="at least one sequence"):
        pad_sequence([])

    with pytest.raises(ValueError, match="trailing shape"):
        pad_sequence([[[1, 2]], [[1]]])
