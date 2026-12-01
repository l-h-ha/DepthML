from .activations import ELU, GELU, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh
from .block import Block
from .layers import (
    BatchNormalization, Conv2d, Dropout, Embedding, Flatten,
    GlobalAveragePooling2D, GRU, LayerNorm, Linear, LSTM, MaxPooling2D,
    MultiheadAttention, RNN, TransformerEncoderLayer,
)

###
###
###

_FIELDS = {
    Linear: ("units",),
    Conv2d: ("filters", "kernel_size", "stride", "padding"),
    MaxPooling2D: ("kernel_size", "stride", "padding"),
    Flatten: (),
    GlobalAveragePooling2D: (),
    Dropout: ("rate",),
    BatchNormalization: ("axis", "momentum", "epsilon"),
    Embedding: ("num_embeddings", "embedding_dim", "padding_idx"),
    LayerNorm: ("normalized_shape", "eps", "elementwise_affine", "bias"),
    MultiheadAttention: ("embed_dim", "num_heads", "bias"),
    RNN: ("hidden_size", "return_sequences"),
    GRU: ("hidden_size", "return_sequences"),
    LSTM: ("hidden_size", "return_sequences"),
    TransformerEncoderLayer: ("embed_dim", "num_heads", "dim_feedforward", "dropout", "norm_first"),
    ELU: ("alpha",),
    GELU: (),
    LeakyReLU: ("alpha",),
    ReLU: (),
    Sigmoid: (),
    Softmax: ("axis",),
    Tanh: (),
}

_LAYERS = {layer.__name__: layer for layer in _FIELDS}

def _layer_kind(layer: Block) -> str:
    kind = type(layer)

    if kind not in _FIELDS:
        raise TypeError(f"Cannot save layer {kind.__name__}.")

    return kind.__name__

def _layer_config(layer: Block) -> dict:
    if type(layer) is TransformerEncoderLayer:
        options = {
            "embed_dim": layer.self_attn.embed_dim,
            "num_heads": layer.self_attn.num_heads,
            "dim_feedforward": layer.linear1.units,
            "dropout": layer.dropout.rate,
            "norm_first": layer.norm_first,
        }
    else:
        fields = _FIELDS[_LAYERS[_layer_kind(layer)]]
        options = {name: getattr(layer, name) for name in fields}
        if type(layer) is LayerNorm:
            options["bias"] = layer._use_bias

    return {**options, "name": layer.name, "training": bool(vars(layer)["training"])}

def _make_layer(kind: str, config: dict) -> Block:
    if not isinstance(kind, str) or kind not in _LAYERS:
        raise ValueError("Unknown model layer.")

    layer_type = _LAYERS[kind]

    if (
        not isinstance(config, dict) or config.keys() != {"name", "training", *_FIELDS[layer_type]}
        or not isinstance(config["name"], str) or not isinstance(config["training"], bool)
    ):
        raise ValueError(f"Invalid {kind} settings.")

    layer = layer_type(**{name: config[name] for name in _FIELDS[layer_type]})
    layer.name = config["name"]
    layer.training = config["training"]
    return layer
