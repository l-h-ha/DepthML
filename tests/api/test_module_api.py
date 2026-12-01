import numpy as np
import pytest
from depthtensor import Tensor

from depthml import BatchNormalization, Dropout, Sequential

def test_module_train_eval_set_nested_modes():
    dropout = Dropout(rate=1.)
    inner = Sequential(dropout)
    model = Sequential(inner)
    model.build((2,))
    x = Tensor([[1., 2.]])

    assert model.eval() is model
    assert not model.training and not inner.training and not dropout.training
    assert model(x) is x

    assert model.train() is model
    assert model.training and inner.training and dropout.training
    np.testing.assert_array_equal(model(x).data, [[0., 0.]])

    with pytest.raises(ValueError, match="boolean"):
        model.train("yes")

    assert model.training and inner.training and dropout.training

def test_named_modules_visits_nested_and_shared_blocks_once():
    leaf = Dropout()
    child = Sequential(leaf)
    model = Sequential(child, child)
    model.children_by_name = {"extra.layer": (Dropout(),)}
    child.parent = model

    assert list(model.named_modules()) == [
        ("", model),
        ("children_by_name.extra%2Elayer.0", model.children_by_name["extra.layer"][0]),
        ("layers.0", child),
        ("layers.0.layers.0", leaf),
    ]

    model.eval()

    assert all(not block.training for _, block in model.named_modules())

@pytest.mark.parametrize("built_paths", [False, True])
def test_shared_containers_have_linear_mode_changes(built_paths):
    class CountedList(list):
        visits = 0

        def __iter__(self):
            self.visits += 1
            return super().__iter__()

    leaf = Dropout()
    containers = [CountedList([leaf])]
    for _ in range(6):
        containers.append(CountedList([containers[-1], containers[-1]]))

    model = Sequential()
    if built_paths:
        model.extra = containers[-1]
    model.build((2,))
    model.extra = containers[-1]
    for container in containers:
        container.visits = 0

    model.eval()

    assert not leaf.training
    assert all(container.visits == 1 for container in containers)

    assert list(model.named_modules()) == [("", model), ("extra" + ".0"*len(containers), leaf)]
    assert sum(container.visits for container in containers) <= len(containers)**2

def test_named_modules_keeps_the_built_path_after_container_replacement():
    model = Sequential()
    leaf = Dropout()
    model.first = [None]
    model.second = [leaf]
    model.build((2,))
    model.first = model.second

    assert list(model.named_modules()) == [("", model), ("second.0", leaf)]

def test_named_buffers_finds_declared_and_registered_buffers():
    norm = BatchNormalization()
    model = Sequential(norm, norm)
    model.build((2,))
    model.alias = norm
    model.alias_layers = model.layers
    counter = Tensor(0)
    model.register_buffer("count", counter)
    norm.register_buffer("count_alias", counter)
    norm.temporary = Tensor([1., 2.])

    buffers = dict(model.named_buffers())

    assert set(buffers) == {"count", "layers.0.moving_mean", "layers.0.moving_variance"}
    assert buffers["count"] is counter
    assert buffers["layers.0.moving_mean"] is norm.moving_mean
    assert buffers["layers.0.moving_variance"] is norm.moving_variance
    assert buffers.keys() <= model.state_dict().keys()

def test_register_tensor_can_replace_its_role():
    model = Sequential()
    model.build((2,))
    model.register_buffer("scale", Tensor([1., 2.]))
    param = Tensor([3., 4.], requires_grad=True)
    model.register_parameter("scale", param)

    assert dict(model.parameters()) == {"scale": param}
    assert list(model.named_buffers()) == []
    np.testing.assert_array_equal(model.state_dict()["scale"], [3., 4.])

    buffer = Tensor([5., 6.])
    model.register_buffer("scale", buffer)

    assert list(model.parameters()) == []
    assert dict(model.named_buffers()) == {"scale": buffer}
    assert "scale" not in model._registered_parameters
    np.testing.assert_array_equal(model.state_dict()["scale"], [5., 6.])

def test_register_parameter_keeps_declared_buffers():
    norm = BatchNormalization()
    norm.build((2,), "cpu")
    mean = Tensor([1., 2.])
    norm.register_buffer("moving_mean", mean)

    with pytest.raises(ValueError, match="declared buffer"):
        norm.register_parameter("moving_mean", Tensor([0., 0.], requires_grad=True))

    assert dict(norm.named_buffers())["moving_mean"] is mean
