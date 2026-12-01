import numpy as np
import pytest

from depthml import BatchNormalization, Linear, Sequential, SGD, Tensor, load_checkpoint, save_checkpoint
from depthml.block import Block

def test_state_paths_in_nested_blocks():
    def build(reverse=False):
        model = Sequential(Linear(1))
        model.build((2,))

        layer = Linear(1)
        layer.build((2,), device="cpu")
        layer.parent = model
        layer.w.requires_grad = False
        extra = Tensor(np.float32(3))
        model.register_buffer("scale", extra)
        entries = [("layer.with.dot", ([layer],)), ("shared", layer), ("scale", extra)]
        model.parts = dict(reversed(entries) if reverse else entries)
        model.parts["cycle"] = model.parts
        return model

    source = build()
    target = build(reverse=True)
    state = source.state_dict()

    assert set(state) == {
        "layers.0.b", "layers.0.w", "parts.layer%2Ewith%2Edot.0.0.b",
        "parts.layer%2Ewith%2Edot.0.0.w", "scale",
    }
    target.load_state_dict(state)

    for name, value in target.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

    legacy = dict(state)
    legacy["parts.scale"] = legacy.pop("scale")
    target.scale.data[...] = 1
    target.load_state_dict(legacy)

    assert target.scale.item() == 3

    with pytest.raises(ValueError, match="State supplies scale more than once"):
        target.load_state_dict({**state, "parts.scale": np.array(4, dtype=np.float32)})

    assert target.scale.item() == 3

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_load_state_keeps_tensor_refs_and_running_stats(device):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError:
            count = 0
        if count == 0:
            pytest.skip("CUDA device unavailable")

    source = Sequential(Linear(2), BatchNormalization())
    source.build((2,))
    source[0].w.data[...] = [[0.25, 0.5], [1.0, 2.0]]
    inputs = np.array([[1.0, 3.0], [2.0, 4.0]], dtype=np.float64)
    source(Tensor(inputs))
    state = source.state_dict()

    target = Sequential(Linear(2), BatchNormalization(), device=device)
    target.build((2,))
    optimizer = SGD(target.parameters(), learning_rate=0.1)
    weight = target[0].w
    weight_data = weight.data
    variance = target[1].moving_variance

    assert variance.data.dtype != state["layers.1.moving_variance"].dtype
    target.load_state_dict(state)

    assert optimizer.parameters[0][1] is weight is target[0].w
    assert weight.data is weight_data
    assert variance is target[1].moving_variance
    assert variance.device == device
    assert variance.data.dtype == state["layers.1.moving_variance"].dtype
    for name, value in target.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

    source.training = target.training = False
    expected = source(Tensor(inputs)).data
    actual = target(Tensor(inputs, device=device)).data

    np.testing.assert_allclose(actual if device == "cpu" else actual.get(), expected)

    state["layers.0.w"].fill(0)

    np.testing.assert_array_equal(target.state_dict()["layers.0.w"], [[0.25, 0.5], [1.0, 2.0]])

@pytest.mark.parametrize("field", ["shape", "dtype", "keys"])
def test_load_state_validates_before_writing(field):
    model = Sequential(Linear(1))
    model.build((2,))
    original = model.state_dict()
    state = model.state_dict()
    state["layers.0.b"].fill(5)

    if field == "shape":
        state["layers.0.w"] = np.zeros((3, 1), dtype=np.float32)
    elif field == "dtype":
        state["layers.0.w"] = state["layers.0.w"].astype(np.float64)
    else:
        del state["layers.0.w"]

    with pytest.raises(ValueError, match=field):
        model.load_state_dict(state)

    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, original[name])

def test_state_skips_runtime_input_and_keeps_registered_buffer():
    class LoggedLinear(Linear):
        def build(self, input_shape, device):
            super().build(input_shape, device)
            self.register_buffer("scale", Tensor(np.float32(1), device=device))

        def __call__(self, x):
            self.last_input = x
            return super().__call__(x) * self.scale

    source = Sequential(LoggedLinear(1))
    target = Sequential(LoggedLinear(1))
    source.build((2,))
    target.build((2,))
    source[0].scale.data[...] = 3
    x = Tensor(np.array([[1., 2.]], dtype=np.float32), requires_grad=True)
    expected = source(x).data.copy()

    state = source.state_dict()

    assert set(state) == {"layers.0.w", "layers.0.b", "layers.0.scale"}
    target.load_state_dict(state)

    np.testing.assert_array_equal(target(x).data, expected)

def test_rebuilding_keeps_cached_input_out_of_state():
    class LoggedSequential(Sequential):
        def __call__(self, x):
            self.last_input = x
            return super().__call__(x)

    source = LoggedSequential(Linear(1))
    source.build((2,))
    source(Tensor(np.ones((1, 2), dtype=np.float32), requires_grad=True))
    source.build((2,))

    assert set(source.state_dict()) == {"layers.0.w", "layers.0.b"}

    source.add(Linear(1))
    source.build((2,))
    state = source.state_dict()

    assert set(state) == {"layers.0.w", "layers.0.b", "layers.1.w", "layers.1.b"}

    target = LoggedSequential(Linear(1), Linear(1))
    target.build((2,))
    target.load_state_dict(state)
    for name, value in target.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

def test_runtime_aliases_keep_checkpoint_keys(tmp_path):
    class Model(Sequential):
        def __init__(self, *layers):
            super().__init__(*layers)
            self.weights = {"factor": Tensor(np.float32(3), requires_grad=True)}
            self.register_buffer("scale", Tensor(np.float32(4)))

        def __call__(self, x):
            self.aliases = {"layers": self.layers, "weights": self.weights, "scale": self.scale}
            return super().__call__(x)

    source = Model(Linear(1))
    source.build((2,))
    original = source.state_dict()
    source(Tensor(np.ones((1, 2), dtype=np.float32)))

    assert source.state_dict().keys() == original.keys()

    source.add(Linear(1))
    source.build((2,))
    state = source.state_dict()

    assert set(state) == {"layers.0.w", "layers.0.b", "layers.1.w", "layers.1.b", "scale", "weights.factor"}
    path = tmp_path / "model.npz"
    save_checkpoint(path, source)

    target = Model(Linear(1), Linear(1))
    target.build((2,))
    load_checkpoint(path, target)
    for name, value in target.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

def test_state_skips_runtime_input_from_delegated_parameters():
    class LoggedLinear(Linear):
        def __call__(self, x):
            self.last_input = x
            return super().__call__(x)

        def parameters(self):
            yield from super().parameters()

    source, target = LoggedLinear(1), LoggedLinear(1)
    source.build((2,), "cpu")
    target.build((2,), "cpu")
    source(Tensor(np.ones((1, 2), dtype=np.float32), requires_grad=True))

    state = source.state_dict()

    assert set(state) == {"w", "b"}
    target.load_state_dict(state)

def test_register_parameter_after_build_saves_and_trains(tmp_path):
    source, target = Linear(1), Linear(1)
    source.build((2,), "cpu")
    target.build((2,), "cpu")
    source.b = Tensor(np.array([4.], dtype=np.float32), requires_grad=True)
    source.register_parameter("scale", Tensor(np.float32(3), requires_grad=True))
    scale = Tensor(np.float32(1), requires_grad=True)
    target.register_parameter("scale", scale)
    optimizer = SGD(target.parameters(), learning_rate=0.1)

    path = tmp_path / "model.npz"
    save_checkpoint(path, source)
    load_checkpoint(path, target)

    assert dict(target.parameters())["scale"] is target.scale is scale
    assert scale.item() == 3
    assert target.b.item() == 4

    (target.scale * 2).backward()
    optimizer.step()

    assert target.scale.item() == pytest.approx(2.8)

def test_register_tensors_on_class_placeholder_and_slots(tmp_path):
    class RegisteredLinear(Linear):
        __slots__ = ("offset", "count")
        scale: Tensor | None = None

        def __call__(self, x):
            return super().__call__(x) * self.scale + self.offset

    def build(scale, offset, count):
        layer = RegisteredLinear(1)
        layer.build((2,), "cpu")
        layer.register_buffer("scale", Tensor(np.float32(scale)))
        layer.register_buffer("count", Tensor(np.int32(count)))
        layer.register_parameter("offset", Tensor(np.float32(offset), requires_grad=True))
        return layer

    source = build(3, 4, 5)
    target = build(0, 1, 2)
    offset = target.offset
    parameters = dict(target.parameters())

    assert set(parameters) == {"w", "b", "offset"}
    assert parameters["offset"] is offset
    optimizer = SGD(target.parameters(), learning_rate=0.1)

    path = tmp_path / "model.npz"
    save_checkpoint(path, source)
    load_checkpoint(path, target)

    assert target.scale.item() == 3
    assert target.offset is offset
    assert offset.item() == 4
    assert target.count.item() == 5

    x = Tensor(np.zeros((1, 2), dtype=np.float32))
    target(x).sum().backward()
    optimizer.step()

    assert offset.item() == pytest.approx(3.9)

@pytest.mark.parametrize("registered", [False, True])
def test_reserved_buffer_name_leaves_state_intact(registered):
    model = Linear(1)
    model.build((2,), "cpu")
    if registered:
        model.register_buffer("extra_buffer", Tensor(np.float32(1)))
        model.register_parameter("extra_parameter", Tensor(np.float32(2), requires_grad=True))

    names = (
        "_built_layout", "_built_members", "_built_parameters", "_registered_buffers",
        "_registered_parameters", "build", "training",
    )
    original = {name: vars(model).get(name) for name in names}
    state = model.state_dict()
    for name in names:
        with pytest.raises(ValueError, match="Buffer name"):
            model.register_buffer(name, Tensor(np.float32(3)))

    assert all(vars(model).get(name) is value for name, value in original.items())
    for name, value in model.state_dict().items():
        np.testing.assert_array_equal(value, state[name])

def test_state_includes_parameters_from_an_override():
    class SlotLayer(Block):
        __slots__ = ("w",)

        def build(self, input_shape, device):
            self.w = Tensor(np.ones((input_shape[-1], 1), dtype=np.float32), device=device, requires_grad=True)
            self.built = True

        def compute_output_shape(self, input_shape):
            return (1,)

        def __call__(self, x):
            return x @ self.w

        def parameters(self):
            yield "w", self.w

    model = Sequential(SlotLayer())
    model.build((2,))
    state = model.state_dict()

    assert set(state) == {"layers.0.w"}
    weight = model[0].w
    weight.data.fill(3)
    model.load_state_dict(state)

    assert model[0].w is weight
    np.testing.assert_array_equal(weight.data, [[1.], [1.]])

@pytest.mark.parametrize("conflict", [False, True])
def test_load_state_checks_shared_storage_before_writing(conflict):
    class SharedLayer(Linear):
        def build(self, input_shape, device):
            data = np.array([1., 2., 3.], dtype=np.float32)
            self.left = Tensor(data[:2], requires_grad=True)
            self.right = Tensor(data[:0:-1], requires_grad=True)
            self.register_buffer("first", Tensor(np.float32(1)))
            self.built = True

    layer = SharedLayer(1)
    layer.build((2,), "cpu")
    saved = layer.state_dict()
    state = layer.state_dict()
    state["first"][...] = 5
    state["left"][:] = [4, 6]
    state["right"][:] = [8, 7 if conflict else 6]

    assert np.shares_memory(layer.left.data, layer.right.data)

    if conflict:
        with pytest.raises(ValueError, match="conflicting values for shared storage"):
            layer.load_state_dict(state)

        expected = saved
    else:
        layer.load_state_dict(state)
        expected = state

    for name, value in layer.state_dict().items():
        np.testing.assert_array_equal(value, expected[name])
