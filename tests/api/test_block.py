import pytest
import numpy as np
from typing import Any

from depthtensor import Tensor, Shape, Device
from depthml import Linear, SGD
from depthml.block import Block

class ConcreteBlock(Block):
    def __init__(self, name: str | None = None, units: int = 1, training: bool = True):
        super().__init__(name=name, training=training)
        self.units = units
        self.weight: Tensor | None = None
        self.bias: Tensor | None = None

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        self.weight = Tensor(
            np.ones((input_shape[-1], self.units)), name="weight", device=device, requires_grad=True
        )
        self.bias = Tensor(np.zeros((self.units,)), name="bias", device=device, requires_grad=True)
        self.built = True

    def __call__(self, x: Tensor, **kwargs) -> Tensor:
        return x

    def compute_output_shape(self, input_shape, **kwargs):
        return (input_shape[0], self.units)

class ContainerBlock(Block):
    def __init__(self, name="container", training=True):
        super().__init__(name=name, training=training)
        self.layer1 = ConcreteBlock(name="l1", units=10)
        self.layer2 = ConcreteBlock(name="l2", units=5)
        self.extra_param = None

    def build(self, input_shape, device, **kwargs):
        self.layer1.build(input_shape, device)
        out_shape = self.layer1.compute_output_shape(input_shape)
        self.layer2.build(out_shape, device)

        self.extra_param = Tensor(np.array([1.0]), name="extra", requires_grad=True)
        self.built = True

    def __call__(self, x):
        return self.layer2(self.layer1(x))

    def compute_output_shape(self, input_shape, **kwargs):
        return self.layer2.compute_output_shape(input_shape)

def test_block_instantiation_defaults():
    """Test that basic attributes are set correctly on init."""
    block = ConcreteBlock()

    assert block.name == "ConcreteBlock"
    assert block.training is True
    assert block.built is False

def test_block_custom_name():
    """Test setting a custom name."""
    block = ConcreteBlock(name="my_dense_layer")

    assert block.name == "my_dense_layer"

def test_abstract_method_enforcement():
    """Ensure Block cannot be instantiated directly."""
    with pytest.raises(TypeError):
        _ = Block()

def test_abstract_method_missing_implementation():
    """Ensure a subclass fails if it doesn't implement all abstract methods."""

    class IncompleteBlock(Block):
        def call(self, *args, **kwargs):
            pass

        # Missing build and compute_output_shape

    with pytest.raises(TypeError):
        _ = IncompleteBlock()

def test_call_method_delegation():
    """Test that __call__ delegates to the user-defined call method."""
    block = ConcreteBlock()
    input_tensor = Tensor(np.array([1, 2, 3]))

    # ConcreteBlock.call just returns x
    output = block(input_tensor)

    assert isinstance(output, Tensor)
    np.testing.assert_array_equal(output.data, input_tensor.data)

def test_parameters_discovery_single_layer():
    """Test finding Tensor objects in a single block."""
    block = ConcreteBlock(units=5)

    # Before build, there are no parameters
    params_pre = list(block.parameters())

    assert len(params_pre) == 0

    # Run build to generate Tensors
    block.build((10, 5), device="cpu")

    params_post = list(block.parameters())

    assert len(params_post) == 2

    param_dict = dict(params_post)

    assert "weight" in param_dict
    assert "bias" in param_dict
    assert isinstance(param_dict["weight"], Tensor)
    assert isinstance(param_dict["bias"], Tensor)

def test_parameters_discovery_nested():
    """
    Test finding Tensor objects recursively in nested blocks.
    Current implementation of Block.parameters yields (name, value).
    Note: The provided implementation does not prefix names (e.g. 'layer1.weight').
    """
    container = ContainerBlock()
    container.build((1, 5), device="cpu")

    params = list(container.parameters())

    # Expectation:
    # layer1 has 2 params (weight, bias)
    # layer2 has 2 params (weight, bias)
    # container has 1 param (extra_param)
    # Total = 5
    assert len(params) == 5

    tensors = [t for _, t in params]
    names = [name for name, _ in params]

    assert all(isinstance(t, Tensor) for t in tensors)
    assert "extra_param" in names

def test_parameters_ignore_non_tensors():
    """Test that integers, lists, etc., are ignored by parameters()."""
    block = ConcreteBlock()
    block.some_int = 10
    block.some_list = [1, 2, 3]
    block.some_numpy = np.array([1])

    block.real_tensor = Tensor(np.array([1.0]), requires_grad=True)

    params = list(block.parameters())

    assert len(params) == 1
    assert params[0][0] == "real_tensor"

def test_parameters_skip_frozen_and_shared_tensors():
    container = ContainerBlock()
    container.build((1, 5), device="cpu")
    container.layer2.weight = container.layer1.weight
    container.layer2.bias.requires_grad = False

    params = [param for _, param in container.parameters()]

    assert len(params) == 3
    assert sum(param is container.layer1.weight for param in params) == 1
    assert all(param.requires_grad for param in params)

def test_parameters_skip_parent_references():
    container = ContainerBlock()
    container.build((1, 5), device="cpu")
    container.layer1.parent = container
    container.layer2.parents = [container, container.layer1]

    expected = [
        container.layer1.weight, container.layer1.bias,
        container.layer2.weight, container.layer2.bias, container.extra_param,
    ]

    assert [id(value) for _, value in container.parameters()] == [id(value) for value in expected]

def test_parameters_in_tuple():
    container = ContainerBlock()
    container.build((1, 5), device="cpu")
    layer = container.layer1
    scale = Tensor(1.0, requires_grad=True, name="scale")
    container.layer1 = (layer, scale)

    params = list(container.parameters())

    assert [name for name, _ in params] == ["weight", "bias", "scale", "weight", "bias", "extra_param"]
    assert params[0][1] is layer.weight
    assert params[2][1] is scale

def test_parameters_in_dict_update_with_sgd():
    class Model(Block):
        def __init__(self):
            super().__init__()
            self.layers = {"projection": Linear(1)}
            self.scales = {}

        def build(self, input_shape, device, **kwargs):
            self.layers["projection"].build(input_shape, device)
            self.scales["output"] = Tensor(np.float32(1.0), device=device, requires_grad=True)
            self.built = True

        def compute_output_shape(self, input_shape, **kwargs):
            return self.layers["projection"].compute_output_shape(input_shape)

        def __call__(self, x, **kwargs):
            return self.layers["projection"](x) * self.scales["output"]

    model = Model()
    model.build((2,), "cpu")
    layer = model.layers["projection"]
    layer.w.data.fill(1.0)
    layer.b.data.fill(0.0)
    scale = model.scales["output"]

    params = list(model.parameters())

    assert {id(param) for _, param in params} == {id(layer.w), id(layer.b), id(scale)}

    optimizer = SGD(params, learning_rate=0.1)
    x = Tensor(np.array([[2.0, 3.0]], dtype=np.float32))
    model(x).sum().backward()
    optimizer.step()

    np.testing.assert_allclose(layer.w.data, [[0.8], [0.7]])
    np.testing.assert_allclose(layer.b.data, [-0.1])
    np.testing.assert_allclose(scale.data, 0.5)

def test_parameters_skip_parent_references_in_override():
    class Layer(ConcreteBlock):
        calls = 0

        def parameters(self):
            self.calls += 1
            yield "custom_weight", self.weight
            yield from super().parameters()

    container = ContainerBlock()
    container.layer1 = Layer(units=10)
    container.layer2 = Layer(units=5)
    container.build((1, 5), device="cpu")
    container.layer1.parent = container
    container.layer2.parent = container

    names = [name for name, _ in container.parameters()]

    assert names == ["custom_weight", "bias", "custom_weight", "bias", "extra_param"]
    assert container.layer1.calls == container.layer2.calls == 1

def test_training_flag():
    """Test that the training flag can be toggled."""
    block = ConcreteBlock(training=False)

    assert block.training is False

    block.training = True

    assert block.training is True
