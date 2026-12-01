import numpy as np
import pytest

from depthml import Linear, SGD, Sequential, load_checkpoint, save_checkpoint

@pytest.fixture(params=["cpu", "cuda"])
def device_arrays(request):
    if request.param == "cpu":
        return "cpu", np

    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("CUDA device unavailable.")

    return "cuda", cp

@pytest.mark.parametrize("stride", [-1, 0, 1])
@pytest.mark.parametrize("conflict", [False, True])
def test_checkpoint_checks_overlap_in_one_weight(tmp_path, device_arrays, stride, conflict):
    device, xp = device_arrays
    source = Sequential(Linear(2))
    source.build((2,))
    values = np.array([[1., 2.], [2., 3.]], dtype=source[0].w.dtype)
    if stride == 0:
        values.fill(1)
    if conflict:
        values[1, 0] = 4

    source[0].w.data[...] = values
    source[0].b.data.fill(10)
    path = tmp_path / "model.npz"
    save_checkpoint(path, source, SGD(source.parameters(), learning_rate=0.1))

    target = Sequential(Linear(2), device=device)
    target.build((2,))
    target[0].b.data.fill(-1)
    weight = target[0].w
    storage = xp.full(3, -2, dtype=weight.dtype)
    start = storage[-1:] if stride < 0 else storage
    view = xp.lib.stride_tricks.as_strided(start, shape=(2, 2), strides=(stride * storage.itemsize,) * 2)
    weight.data = view
    optimizer = SGD(target.parameters(), learning_rate=0.9)
    before = target.state_dict()

    if conflict:
        with pytest.raises(ValueError, match="conflicting values for shared storage"):
            load_checkpoint(path, target, optimizer)

        expected = before
        assert optimizer.learning_rate == 0.9
    else:
        load_checkpoint(path, target, optimizer)
        expected = source.state_dict()
        assert optimizer.learning_rate == 0.1

    assert weight.data is view
    for name, value in target.state_dict().items():
        np.testing.assert_array_equal(value, expected[name])

def test_load_state_keeps_disjoint_interleaved_view(device_arrays):
    device, xp = device_arrays
    model = Sequential(Linear(2), device=device)
    model.build((3,))
    weight = model[0].w
    storage = xp.zeros(8, dtype=weight.dtype)
    size = storage.itemsize
    view = xp.lib.stride_tricks.as_strided(storage, shape=(3, 2), strides=(2 * size, 3 * size))
    weight.data = view
    state = model.state_dict()
    state["layers.0.w"][...] = [[1, 2], [3, 4], [5, 6]]

    model.load_state_dict(state)

    assert weight.data is view
    np.testing.assert_array_equal(model.state_dict()["layers.0.w"], state["layers.0.w"])
