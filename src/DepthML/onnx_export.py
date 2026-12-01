from operator import index
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from depthtensor import Tensor

from .activations import ELU, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh
from .layers import Conv2d, Dropout, Flatten, GlobalAveragePooling2D, Linear, MaxPooling2D
from .models import Sequential

###
###
###

_ACTIVATIONS = {
    ReLU: "Relu",
    LeakyReLU: "LeakyRelu",
    ELU: "Elu",
    Sigmoid: "Sigmoid",
    Tanh: "Tanh",
    Softmax: "Softmax",
}

def export_onnx(path: str | PathLike[str], model: Sequential) -> None:
    """
    Export a built float32 Sequential model for ONNX inference.

    Parameters
    ----------
    path : str or path-like
        ONNX file to write or replace.
    model : Sequential
        Built model with a fixed sample shape. The batch size can vary.

    Notes
    -----
    The graph takes `input` and returns `output`. Dropout uses evaluation mode.
    """
    if type(model) is not Sequential:
        raise TypeError("ONNX export requires a built-in Sequential model.")
    if not model.built or not hasattr(model, "_input_shape"):
        raise ValueError("Build the model before exporting it.")

    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ModuleNotFoundError as exc:
        if exc.name != "onnx":
            raise

        raise ModuleNotFoundError("Install onnx to export models.") from exc

    nodes = []
    initializers = []
    weights = {}

    def emit(op, *inputs, **attrs):
        output = f"v{len(nodes)}"
        nodes.append(helper.make_node(op, list(inputs), [output], **attrs))
        return output

    def constant(data):
        name = f"p{len(initializers)}"
        initializers.append(numpy_helper.from_array(data, name))
        return name

    def weight(tensor, shape, name):
        if not isinstance(tensor, Tensor) or tensor.dtype != np.float32 or tensor.shape != shape:
            raise ValueError(f"{name} must be float32 with shape {shape}.")

        key = id(tensor)

        if key not in weights:
            data = tensor.data if tensor.device == "cpu" else tensor.data.get()
            weights[key] = constant(data)

        return weights[key]

    def layer_node(layer, value, shape):
        kind = type(layer)

        if kind is Sequential:
            for child in layer.layers:
                value, shape = layer_node(child, value, shape)

            return value, shape

        if kind is Linear:
            units = index(layer.units)
            w = weight(layer.w, (shape[-1], units), f"{layer.name}.w")
            value = emit("MatMul", value, w)

            if layer.b is not None:
                value = emit("Add", value, weight(layer.b, (units,), f"{layer.name}.b"))
        elif kind is Conv2d:
            channels, _, _ = shape
            filters = index(layer.filters)
            kernel = index(layer.kernel_size)
            w = weight(layer.w, (filters, channels, kernel, kernel), f"{layer.name}.w")
            inputs = [value, w]

            if layer.b is not None:
                inputs.append(weight(layer.b, (filters,), f"{layer.name}.b"))

            value = emit("Conv", *inputs, pads=[index(layer.padding)]*4, strides=[index(layer.stride)]*2)
        elif kind is MaxPooling2D:
            padding = index(layer.padding)

            if padding:
                # DepthML includes padded zeros in the maximum.
                pads = constant(np.array([0, 0, padding, padding]*2, dtype=np.int64))
                value = emit("Pad", value, pads)

            kernel = index(layer.kernel_size)
            stride = kernel if layer.stride is None else index(layer.stride)
            value = emit("MaxPool", value, kernel_shape=[kernel]*2, strides=[stride]*2)
        elif kind is GlobalAveragePooling2D:
            if len(shape) != 3:
                raise ValueError("GlobalAveragePooling2D needs samples with shape (C, H, W).")

            value = emit("Cast", value, to=TensorProto.DOUBLE)
            value = emit("ReduceMean", value, axes=[2, 3], keepdims=0)
            value = emit("Cast", value, to=TensorProto.FLOAT)
        elif kind is Flatten:
            value = emit("Flatten", value, axis=1)
        elif kind in _ACTIVATIONS:
            attrs = {}

            if kind is LeakyReLU or kind is ELU:
                if np.result_type(np.float32, layer.alpha) != np.float32:
                    raise ValueError(f"{layer.name}.alpha must keep float32 outputs.")

                attrs["alpha"] = float(layer.alpha)
            elif kind is Softmax:
                attrs["axis"] = index(layer.axis)

            value = emit(_ACTIVATIONS[kind], value, **attrs)
        elif kind is not Dropout:
            raise TypeError(f"ONNX export does not support {kind.__name__}.")

        return value, layer.compute_output_shape(shape)

    ###

    shape = tuple(index(size) for size in model._input_shape)
    value, output_shape = layer_node(model, "input", shape)
    nodes.append(helper.make_node("Identity", [value], ["output"]))
    graph = helper.make_graph(
        nodes, model.name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", *shape])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", *map(index, output_shape)])],
        initializer=initializers,
    )
    exported = helper.make_model_gen_version(
        graph, producer_name="DepthML", opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(exported, full_check=True)

    ###

    path = Path(path)
    temp = None

    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            onnx.save(exported, file)

        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
