import pytest
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from threading import Event, current_thread
from typing import Any

from depthtensor import Tensor, Shape, Device
from depthml import BatchNormalization, Dropout, Linear, MeanSquaredError, Reduction, ReLU, SGD, Sequential, batches
from depthml.block import Block

class MockLayer(Block):
    def __init__(self, units: int, name: str = "mock_layer"):
        super().__init__(name=name)
        self.units = units
        self.built_shape = None
        self.built_device = None

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        self.built_shape = input_shape
        self.built_device = device

        self.w = Tensor(np.zeros((input_shape[-1], self.units)), name=f"{self.name}_w", requires_grad=True)
        self.built = True

    def compute_output_shape(self, input_shape: Shape, **kwargs) -> Shape:
        return input_shape[:-1] + (self.units,)

    def __call__(self, x: Tensor, **kwargs: Any) -> Tensor:
        out_shape = x.shape[:-1] + (self.units,)
        return Tensor(np.zeros(out_shape), device=x.device)

def test_sequential_initialization_empty():
    """Test initializing an empty Sequential model."""
    model = Sequential()

    assert len(model) == 0
    assert model.name == "sequential"
    assert model.device == "cpu"
    assert model.training is True
    assert model.built is False

def test_sequential_initialization_with_layers():
    """Test initializing Sequential with a list of layers."""
    l1 = MockLayer(10)
    l2 = MockLayer(5)
    model = Sequential(l1, l2, name="my_model", device="cuda")

    assert len(model) == 2
    assert model.layers[0] is l1
    assert model.layers[1] is l2
    assert model.name == "my_model"
    assert model.device == "cuda"

def test_sequential_add_layer():
    """Test the add() method appends layers correctly."""
    model = Sequential()
    l1 = MockLayer(10)

    model.add(l1)

    assert len(model) == 1
    assert model.layers[0] is l1

def test_sequential_build_flow():
    """
    Test that calling build() on Sequential correctly calls build()
    on all sub-layers and propagates the output shape to the next layer.
    """
    l1 = MockLayer(units=32, name="l1")
    l2 = MockLayer(units=10, name="l2")
    model = Sequential(l1, l2, device="cpu")

    input_shape = (64, 128)
    model.build(input_shape)

    assert model.built is True

    assert l1.built is True
    assert l1.built_shape == (64, 128)
    assert l1.built_device == "cpu"

    assert l2.built is True
    assert l2.built_shape == (64, 32)
    assert l2.built_device == "cpu"

def test_sequential_compute_output_shape():
    """Test that compute_output_shape chains correctly through layers."""
    l1 = MockLayer(32)
    l2 = MockLayer(10)
    model = Sequential(l1, l2)

    input_shape = (1, 128)
    output_shape = model.compute_output_shape(input_shape)

    # l1 changes 128 -> 32
    # l2 changes 32 -> 10
    # Expected result: (1, 10)
    assert output_shape == (1, 10)

def test_sequential_call_forward_pass():
    """Test that __call__ pipes data through all layers sequentially."""
    l1 = MockLayer(32)
    l2 = MockLayer(10)
    model = Sequential(l1, l2)

    x_in = Tensor(np.zeros((5, 128)))

    out = model(x_in)

    assert out.shape == (5, 10)

def test_sequential_getitem_index():
    """Test accessing layers by index (model[i])."""
    l1 = MockLayer(10)
    l2 = MockLayer(20)
    model = Sequential(l1, l2)

    assert model[0] is l1
    assert model[1] is l2

    with pytest.raises(IndexError):
        _ = model[2]

def test_sequential_getitem_slice():
    """
    Test slicing the Sequential model (model[0:2]).
    It should return a NEW Sequential instance with the subset of layers.
    """
    layers = [MockLayer(i) for i in range(5)]
    model = Sequential(*layers, name="main_model", device="cpu")

    sub_model = model[0:3]

    assert isinstance(sub_model, Sequential)
    assert len(sub_model) == 3
    assert sub_model.layers[0] is layers[0]
    assert sub_model.layers[2] is layers[2]

    assert sub_model.name == "main_model"
    assert sub_model.device == "cpu"

def test_sequential_parameters_collection():
    """
    Test that Sequential correctly exposes parameters from its sub-layers.
    (This relies on the base Block.parameters() logic working correctly).
    """
    l1 = MockLayer(10, name="l1")
    l2 = MockLayer(5, name="l2")
    model = Sequential(l1, l2)
    model.build((1, 20))

    params = list(model.parameters())
    param_names = [name for name, val in params]

    assert len(params) == 2
    assert "w" in param_names

    for _, val in params:
        assert isinstance(val, Tensor)

def test_device_propagation():
    """Test that the device specified in Sequential is passed to layers during build."""
    l1 = MockLayer(10)
    model = Sequential(Sequential(l1), device="cuda")

    model.build((1, 10))

    assert l1.built_device == "cuda"

def test_self_containment():
    """Test that Sequential can call containing an object of its own class."""
    l1 = Sequential(
        MockLayer(10, name="l1"),
        MockLayer(5, name="l2"),
        device="cpu",
    )
    model = Sequential(l1, device="cpu")
    model.build((5, 10))

    assert l1.device == "cpu"
    assert model.device == "cpu"
    assert l1.built is True
    assert model.built is True

    tensor = Tensor(np.zeros((5, 10)))
    out = model(tensor)

    assert out.shape == (5, 5)

def test_nested_evaluation_preserves_layer_modes_and_running_stats():
    dropout = Dropout(rate=1.0)
    batch_norm = BatchNormalization()
    model = Sequential(Sequential(dropout, batch_norm), training=False)
    model.build((2,))
    x = Tensor(np.full((3, 2), 4.0))

    assert np.all(model(x).data > 0)
    assert np.all(batch_norm.moving_mean.data == 0)
    assert dropout.training and batch_norm.training
    assert model[:1].training is False

    model.training = True

    np.testing.assert_array_equal(model(x).data, np.zeros(x.shape))
    model.layers[0].layers[0] = Dropout(rate=0.0)
    model(x)

    assert np.all(batch_norm.moving_mean.data > 0)

def test_custom_nested_layers_use_model_training_mode():
    class Wrapper(Block):
        def __init__(self, child, training=True):
            super().__init__(training=training)
            self.child = child

        def build(self, input_shape, device, **kwargs):
            self.child.build(input_shape, device)
            self.built = True

        def compute_output_shape(self, input_shape, **kwargs):
            return self.child.compute_output_shape(input_shape)

        def __call__(self, x, **kwargs):
            return self.child(x)

    dropout = Dropout(rate=1.0)
    inner = Wrapper(dropout, training=False)
    outer = Wrapper(inner)
    model = Sequential(outer, training=False)
    model.build((2,))
    x = Tensor([[1., 1.]])

    np.testing.assert_array_equal(model(x).data, x.data)
    assert (outer.training, inner.training, dropout.training) == (True, False, True)

    model.training = True

    np.testing.assert_array_equal(model(x).data, np.zeros(x.shape))
    assert (outer.training, inner.training, dropout.training) == (True, False, True)

def test_unrelated_eval_model_keeps_its_mode():
    evaluate = Sequential(Dropout(rate=1.0), training=False)
    evaluate.build((2,))

    class CallExternal(MockLayer):
        def __call__(self, x, **kwargs):
            return evaluate(x)

    train = Sequential(CallExternal(2), training=True)
    train.build((2,))
    x = Tensor([[1., 1.]])

    np.testing.assert_array_equal(train(x).data, x.data)
    assert evaluate.training is False

def test_slice_build_keeps_parent_weights():
    model = Sequential(Linear(2), Linear(1))
    model.build((3,))
    view = model[1:]
    weight = model[1].w
    weight.data.fill(2)
    optim = SGD(model.parameters(), learning_rate=0.1)

    assert view.built
    view.build((2,))
    view(Tensor([[1., 1.]])).sum().backward()
    optim.step()

    assert view[0].w is weight
    np.testing.assert_allclose(weight.data, np.full((2, 1), 1.9))

def test_build_after_add_keeps_existing_weights():
    model = Sequential(Linear(2))
    model.build((3,))
    weight = model[0].w

    model.add(Linear(1))

    assert not model.built
    model.build((3,))

    assert model.built
    assert model[0].w is weight
    assert model(Tensor([[1., 1., 1.]])).shape == (1, 1)

def test_nested_add_marks_the_model_for_building():
    inner = Sequential(Linear(2))
    model = Sequential(Sequential(inner))
    model.build((3,))
    weight = inner[0].w

    inner.add(Linear(1))

    assert not model.built
    assert model[:].built is False
    model.build((3,))

    assert model.built
    assert inner[0].w is weight
    assert model(Tensor([[1., 1., 1.]])).shape == (1, 1)

def test_reuse_dropout_with_different_shapes():
    dropout = Dropout(rate=0.0)
    model = Sequential(dropout, Linear(2), dropout)
    model.build((3,))

    assert model(Tensor([[1., 1., 1.]])).shape == (1, 2)

def test_build_rejects_wrong_feature_count_and_keeps_weights():
    model = Sequential(Linear(2))
    model.build((3,))
    weight = model[0].w

    with pytest.raises(ValueError, match="Input features must match"):
        model.build((4,))

    assert model.built
    assert model[0].w is weight
    assert model(Tensor([[1., 1., 1.]])).shape == (1, 2)

def test_failed_build_can_retry_with_shared_layer():
    shared = Linear(2)
    model = Sequential(shared, shared)

    with pytest.raises(ValueError, match="Input features must match"):
        model.build((3,))

    assert not model.built
    assert not shared.built
    assert shared.w is None
    model.build((2,))

    assert model.built
    assert model(Tensor([[1., 1.]])).shape == (1, 2)

def test_failed_build_restores_nested_layers():
    inner = Sequential(Linear(2))
    model = Sequential(inner, Linear(1))
    model.build((3,))
    weight = inner[0].w
    last_weight = model[-1].w
    inner.add(Linear(4))

    with pytest.raises(ValueError, match="Input features must match"):
        model.build((3,))

    assert not model.built
    assert not inner.built
    assert inner[-1].w is None
    assert inner[0].w is weight
    assert model[-1].w is last_weight

def test_building_changed_child_keeps_parent_unbuilt():
    inner = Sequential(Linear(2))
    model = Sequential(inner, Linear(1))
    model.build((3,))
    inner.add(Linear(4))
    inner.build((3,))

    assert inner.built
    assert not model.built
    with pytest.raises(ValueError, match="Input features must match"):
        model.build((3,))

    assert not model.built

def test_shared_dropout_uses_each_calls_mode():
    eval_entered = Event()
    train_entered = Event()
    eval_done = Event()

    class SharedDropout(Dropout):
        def __call__(self, x, **kwargs):
            if current_thread().name.startswith("eval"):
                eval_entered.set()
                assert train_entered.wait(5)
                return super().__call__(x, **kwargs)

            train_entered.set()
            assert eval_done.wait(5)
            return super().__call__(x, **kwargs)

    dropout = SharedDropout(rate=1.0)
    evaluate = Sequential(dropout, training=False)
    train = Sequential(dropout, training=True)
    x = Tensor([[1., 1.]])

    with (
        ThreadPoolExecutor(1, thread_name_prefix="eval") as eval_pool,
        ThreadPoolExecutor(1, thread_name_prefix="train") as train_pool,
    ):
        output_eval = eval_pool.submit(evaluate, x)
        assert eval_entered.wait(5)
        output_train = train_pool.submit(train, x)
        try:
            assert output_eval.result(timeout=5) is x
        finally:
            eval_done.set()

        np.testing.assert_array_equal(output_train.result(timeout=5).data, np.zeros(x.shape))

    assert dropout.training

def test_evaluate_weights_the_last_batch_and_restores_mode():
    dropout = Dropout(rate=1.0)
    model = Sequential(dropout)
    inputs = Tensor([[1.], [1.]])
    tail = Tensor([[4.]])
    inputs_zero = Tensor([[0.], [0.]])
    tail_zero = Tensor([[0.]])
    batches = [(inputs, inputs_zero), (tail, tail_zero)]

    assert model.evaluate(batches, MeanSquaredError()) == pytest.approx(6.0)
    assert model.training and dropout.training
    np.testing.assert_array_equal(model(inputs).data, inputs_zero.data)

def test_evaluate_sum_loss():
    model = Sequential()
    data = [(Tensor([[1.], [2.]]), Tensor([[0.], [0.]])), (Tensor([[3.]]), Tensor([[0.]]))]
    loss = MeanSquaredError(reduction=Reduction.SUM)

    assert model.evaluate(data, loss) == 14.0
    assert model.evaluate(data, lambda y, p: loss(y, p)) == 14.0
    assert model.evaluate(data, lambda y, p: loss(y, p) + 0, reduction=Reduction.SUM) == 14.0

@pytest.mark.parametrize("wrapped", [False, True])
def test_evaluate_matches_flat_targets_to_samples(wrapped):
    model = Sequential(Linear(1))
    model.build((1,))
    model[0].w.data.fill(1)
    model[0].b.data.fill(0)
    x = np.array([[1.], [2.]], dtype=np.float32)
    y = x[:, 0]
    loss = MeanSquaredError()

    def wrapped_loss(y, p):
        return loss(y, p)

    for batch_size in (1, 2):
        data = batches(x, y, batch_size=batch_size)
        assert model.evaluate(data, wrapped_loss if wrapped else loss) == 0.0

    assert loss(Tensor(y), Tensor(x)).item() == 0.5

def test_evaluate_restores_mode_on_error():
    class FailingLayer(MockLayer):
        def __call__(self, x, **kwargs):
            assert self.training is False
            raise RuntimeError("forward failed")

    layer = FailingLayer(1)
    model = Sequential(layer)
    x = Tensor([[1.]])

    with pytest.raises(RuntimeError, match="forward failed"):
        model.evaluate([(x, x)], MeanSquaredError())

    assert model.training and layer.training

def test_evaluate_requires_samples():
    with pytest.raises(ValueError, match="requires at least one sample"):
        Sequential().evaluate([], MeanSquaredError())

def test_evaluate_keeps_mode_in_loss_callback():
    norm = BatchNormalization(momentum=0.5)
    model = Sequential(norm)
    model.build((1,))
    data = Tensor([[2.], [4.]])
    mse = MeanSquaredError()

    def loss(y, prediction):
        assert model.training is False
        return mse(model(y), prediction)

    assert model.evaluate([(data, data)], loss) == 0.0
    assert norm.moving_mean.item() == 0.0
    assert norm.moving_variance.item() == 1.0
    assert model.training and norm.training

def test_evaluate_rejects_unequal_batches():
    data = [(Tensor([[1.], [2.]]), Tensor([[1.]]))]
    with pytest.raises(ValueError, match="same number of rows"):
        Sequential().evaluate(data, MeanSquaredError())

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_training_step(device):
    if device == "cuda":
        cp = pytest.importorskip("cupy")
        try:
            count = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError:
            count = 0
        if count == 0:
            pytest.skip("CUDA device unavailable")

    model = Sequential(Linear(2), ReLU(), Linear(1), device=device)
    model.build((2,))
    model[0].w.data.fill(0.5)
    model[2].w.data.fill(0.5)
    optim = SGD(model.parameters(), learning_rate=0.05)
    loss_fn = MeanSquaredError()
    x = Tensor(np.ones((4, 2), dtype=np.float32), device=device)
    y = Tensor(np.zeros((4, 1), dtype=np.float32), device=device)

    optim.zero_grad()
    loss = loss_fn(y, model(x))
    loss.backward()
    optim.step()

    assert loss_fn(y, model(x)).item() < loss.item()
