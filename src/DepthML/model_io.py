from inspect import getattr_static
from operator import index
from os import PathLike

import numpy as np
from depthtensor import Device, Tensor

from ._model_config import _layer_config, _layer_kind, _make_layer
from .block import Block
from .checkpoint import _open_archive, _read_arrays, _save_archive
from .layers import TransformerEncoderLayer
from .models import Sequential

###
###
###

_ENCODER_PARTS = ("self_attn", "linear1", "linear2", "norm1", "norm2", "dropout")

def _model_layers(model: Sequential) -> tuple[list[dict], list[Block]]:
    layers = []
    records = []
    ids = {}
    active = set()

    def add(layer):
        key = id(layer)

        if key in active:
            raise ValueError("Model layers cannot form a cycle.")
        if key in ids:
            return ids[key]

        i = len(layers)
        ids[key] = i
        layers.append(layer)
        record = {}
        records.append(record)
        active.add(key)

        if type(layer) is Sequential:
            record["kind"] = "Sequential"
            record["config"] = {"name": layer.name, "training": bool(vars(layer)["training"])}
            record["children"] = [add(child) for child in layer.layers]
        else:
            record["kind"] = _layer_kind(layer)
            record["config"] = _layer_config(layer)

            if type(layer) is TransformerEncoderLayer:
                record["children"] = [add(getattr(layer, name)) for name in _ENCODER_PARTS]

        active.remove(key)
        return i

    add(model)
    return records, layers

def _tensor_fields(layer: Block, refs: dict[int, int]) -> dict:
    attrs = vars(layer)
    parameters = attrs.get("_registered_parameters", ())
    buffers = attrs.get("_registered_buffers", ())
    built = attrs.get("_built_parameters", ())
    fields = {}

    for name, tensor in attrs.items():
        if not isinstance(tensor, Tensor):
            continue
        if name not in parameters and name not in buffers and name not in layer._buffer_names and (name,) not in built:
            continue
        if id(tensor) not in refs:
            raise ValueError(f"{layer.name}.{name} must be a leaf tensor.")

        role = "parameter" if name in parameters else "buffer" if name in buffers else None

        if role is None and (not name.isidentifier() or name.startswith("_")):
            raise ValueError(f"Register {layer.name}.{name} before saving it.")

        fields[name] = [refs[id(tensor)], role]

    return fields

def save_model(path: str | PathLike[str], model: Sequential) -> None:
    """
    Save a model's layers, weights, and buffers in one file.

    Parameters
    ----------
    path : str or path-like
        File to write or replace.
    model : Sequential
        Model built with `build(input_shape)` and built-in layers.
    """
    if type(model) is not Sequential:
        raise TypeError("save_model requires a built-in Sequential model.")
    if not hasattr(model, "_input_shape"):
        raise ValueError("Build the model before saving it.")

    records, layers = _model_layers(model)
    weights = list(model._state_tensors().values())
    refs = {id(tensor): i for i, tensor in enumerate(weights)}
    used = set()

    for record, layer in zip(records, layers):
        fields = _tensor_fields(layer, refs)
        record["tensors"] = fields
        used.update(i for i, _ in fields.values())

    if len(used) != len(weights):
        raise TypeError("Model state must belong to its built-in layers.")

    state = {
        "format": "depthml-model",
        "version": 1,
        "input_shape": [index(size) for size in model._input_shape],
        "layers": records,
        "weights": [
            [tensor.data.copy() if tensor.device == "cpu" else tensor.data.get(), tensor.requires_grad]
            for tensor in weights
        ],
    }
    _save_archive(path, state)

###
###
###

def _restore_layers(records: list, device: Device) -> tuple[Sequential, dict[int, Block]]:
    if not isinstance(records, list) or not records:
        raise ValueError("Model file needs layers.")

    layers = {}
    active = set()

    def make(i):
        if type(i) is not int or not 0 <= i < len(records) or i in active:
            raise ValueError("Invalid model layer reference.")
        if i in layers:
            return layers[i]

        active.add(i)
        record = records[i]

        if not isinstance(record, dict):
            raise ValueError("Invalid model layer.")

        kind, config = record["kind"], record["config"]

        if kind == "Sequential":
            children = record["children"]

            if (
                not isinstance(children, list) or not isinstance(config, dict)
                or config.keys() != {"name", "training"} or not isinstance(config["name"], str)
                or not isinstance(config["training"], bool)
            ):
                raise ValueError("Invalid Sequential settings.")

            layer = Sequential(*(make(child) for child in children), device=device, **config)
        else:
            layer = _make_layer(kind, config)

            if type(layer) is TransformerEncoderLayer:
                children = record["children"]

                if not isinstance(children, list) or len(children) != len(_ENCODER_PARTS):
                    raise ValueError("Invalid Transformer encoder layers.")

                for name, child in zip(_ENCODER_PARTS, children):
                    setattr(layer, name, make(child))

        layers[i] = layer
        active.remove(i)
        return layer

    model = make(0)

    if type(model) is not Sequential or len(layers) != len(records):
        raise ValueError("Invalid model structure.")

    return model, layers

def _restore_weights(layer: Block, fields: dict, weights: list[Tensor]) -> None:
    if not isinstance(fields, dict) or any(
        name not in fields for name, value in vars(layer).items() if isinstance(value, Tensor)
    ):
        raise ValueError(f"Invalid weights for {layer.name}.")

    for name, field in fields.items():
        if not isinstance(field, list) or len(field) != 2:
            raise ValueError(f"Invalid weight {name}.")

        i, role = field

        if type(i) is not int or not 0 <= i < len(weights) or role not in ("parameter", "buffer", None):
            raise ValueError(f"Invalid weight {name}.")

        weight = weights[i]
        current = getattr_static(layer, name, None)

        if isinstance(current, Tensor) and current.shape != weight.shape:
            raise ValueError(f"{layer.name}.{name} has the wrong shape.")

        if role is not None:
            requires_grad = weight.requires_grad
            weight.toggle_grad(role == "parameter")
            layer._register_tensor(name, weight, parameter=role == "parameter")
            weight.toggle_grad(requires_grad)
        else:
            if not name.isidentifier() or name.startswith("_") or (current is not None and not isinstance(current, Tensor)):
                raise ValueError(f"Invalid weight name {name}.")

            setattr(layer, name, weight)
            layer._built_parameters.add((name,))

def load_model(path: str | PathLike[str], *, device: Device = "cpu") -> Sequential:
    """
    Build a saved model and restore its weights and buffers.

    Parameters
    ----------
    path : str or path-like
        File made by `save_model`.
    device : {"cpu", "cuda"}, optional
        Device for the loaded model.

    Returns
    -------
    Sequential
        Built model on the requested device.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'.")

    with _open_archive(path, "Model") as (metadata, archive):
        if (
            not isinstance(metadata, dict) or metadata.get("format") != "depthml-model"
            or type(metadata.get("version")) is not int or metadata["version"] != 1
        ):
            raise ValueError("Expected a DepthML model file.")

        state = _read_arrays(metadata, archive)
        shape = state["input_shape"]

        if not isinstance(shape, list) or any(type(size) is not int or size < 0 for size in shape):
            raise ValueError("Invalid model input shape.")

        records = state["layers"]
        entries = state["weights"]

        if not isinstance(entries, list):
            raise ValueError("Invalid model weights.")

        model, layers = _restore_layers(records, device)
        model.build(tuple(shape))

        weights = []

        for entry in entries:
            if not isinstance(entry, list) or len(entry) != 2:
                raise ValueError("Invalid model weight.")

            data, requires_grad = entry

            if not isinstance(data, np.ndarray) or data.dtype.kind not in "biuf" or type(requires_grad) is not bool:
                raise ValueError("Invalid model weight.")

            weights.append(Tensor(data, device=device, requires_grad=requires_grad))

        for i, layer in layers.items():
            _restore_weights(layer, records[i]["tensors"], weights)

    return model
