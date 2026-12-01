from contextlib import nullcontext
from numbers import Integral
from typing import Any

from depthtensor import Device, Shape, Tensor, TensorData, relu

from .attention import MultiheadAttention, _clear_padding, _padding_mask
from .base_layer import BaseLayer
from .dropout import Dropout
from .layer_norm import LayerNorm
from .linear import Linear
from ..block import _build_states

###
###
###

class TransformerEncoderLayer(BaseLayer):
    """
    Apply self-attention and a feed-forward layer with residual connections.

    Parameters
    ----------
    embed_dim : int
        Input and output width.
    num_heads : int
        Attention head count. Must divide embed_dim.
    dim_feedforward : int, optional
        Hidden width of the feed-forward layer.
    dropout : float, optional
        Drop probability for feed-forward activations and residual branches.
    norm_first : bool, optional
        Apply layer normalization before each branch. The default is after each residual sum.
    name : str, optional
        Layer name.
    training : bool, optional
        Initial training mode.
    """
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        *,
        norm_first: bool = False,
        name: str = "transformer_encoder_layer",
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)
        if not isinstance(dim_feedforward, Integral) or isinstance(dim_feedforward, bool) or dim_feedforward <= 0:
            raise ValueError("dim_feedforward must be a positive integer.")

        self.self_attn = MultiheadAttention(embed_dim, num_heads, training=training)
        self.linear1 = Linear(int(dim_feedforward), training=training)
        self.linear2 = Linear(self.self_attn.embed_dim, training=training)
        self.norm1 = LayerNorm(self.self_attn.embed_dim, training=training)
        self.norm2 = LayerNorm(self.self_attn.embed_dim, training=training)
        self.dropout = Dropout(dropout, training=training)
        self.norm_first = norm_first

    def __call__(
        self,
        X: Tensor,
        *,
        attn_mask: Tensor | TensorData | None = None,
        key_padding_mask: Tensor | TensorData | None = None,
        is_causal: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """
        Encode a batch of sequences.

        Parameters
        ----------
        X : Tensor
            Input of shape (batch, length, embed_dim).
        attn_mask : Tensor or array, optional
            Shape (length, length) or (batch * num_heads, length, length).
        key_padding_mask : Tensor or array, optional
            Shape (batch, length). Boolean True or float -inf blocks padding.
            Nonfinite values at blocked positions are treated as zero.
        is_causal : bool, optional
            Block keys after each query position.

        Returns
        -------
        Tensor
            Output with the same shape as X.
        """
        if not self.built:
            raise AttributeError("Build TransformerEncoderLayer before calling it.")

        self.compute_output_shape(X.shape[1:])

        training = self.training

        with X.data.device if X.device == "cuda" else nullcontext():
            if key_padding_mask is not None:
                key_padding_mask, padding = _padding_mask(key_padding_mask, X)
                X = _clear_padding(X, padding)

            query = self.norm1(X) if self.norm_first else X
            attn = self.self_attn(query, attn_mask=attn_mask, key_padding_mask=key_padding_mask, is_causal=is_causal)
            X = X + self.dropout._call_with_training(training, attn)

            if not self.norm_first:
                X = self.norm1(X)

            hidden = self.norm2(X) if self.norm_first else X
            hidden = relu(self.linear1(hidden))
            hidden = self.dropout._call_with_training(training, hidden)
            X = X + self.dropout._call_with_training(training, self.linear2(hidden))
            return X if self.norm_first else self.norm2(X)

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        """
        Build the attention, feed-forward, and normalization layers.

        Parameters
        ----------
        input_shape : Shape
            Sample shape (length, embed_dim).
        device : Device
            Parameter device.
        """
        self.compute_output_shape(input_shape)

        hidden_shape = (input_shape[0], self.linear1.units)
        layers = (
            (self.self_attn, input_shape),
            (self.linear1, input_shape),
            (self.linear2, hidden_shape),
            (self.norm1, input_shape),
            (self.norm2, input_shape),
            (self.dropout, hidden_shape),
        )

        states = _build_states.get()

        if states is None:
            states = []

        start = len(states)
        states.append((self, vars(self).copy()))

        try:
            for layer, shape in layers:
                states.append((layer, vars(layer).copy()))
                layer.build(shape, device=device)
            self.built = True
        except BaseException:
            for layer, state in reversed(states[start:]):
                vars(layer).clear()
                vars(layer).update(state)
            del states[start:]
            raise

    def compute_output_shape(self, input_shape: Shape, **kwargs: Any) -> Shape:
        """Check and return the input sample shape."""
        return self.self_attn.compute_output_shape(input_shape)
