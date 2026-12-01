from contextlib import nullcontext
from numbers import Integral
from typing import Any

from depthtensor import Device, Shape, Tensor, TensorData, add, multiply, where

from .base_layer import BaseLayer
from .linear import linear_op
from ..activations.common_activations import _softmax
from ..initializers import GlorotUniform, Zeros
from ..utils import get_xp
from ..utils._reshape import reshape_op

###
###
###

def _mask_tensor(mask: Tensor | TensorData, x: Tensor, name: str) -> Tensor:
    if not isinstance(mask, Tensor):
        mask = Tensor(mask, device=x.device)

    if mask.device != x.device or (
        x.device == "cuda" and mask.data.device != x.data.device
    ):
        raise ValueError(f"{name} must be on the attention device.")

    return mask

def _padding_mask(mask: Tensor | TensorData, x: Tensor) -> tuple[Tensor, TensorData]:
    mask = _mask_tensor(mask, x, "key_padding_mask")

    if mask.shape != x.shape[:2]:
        raise ValueError(f"key_padding_mask must have shape {x.shape[:2]}.")

    if mask.dtype.kind == "b":
        return mask, mask.data

    if mask.dtype.kind != "f":
        raise TypeError("key_padding_mask must be boolean or floating-point.")

    return mask, get_xp(x.data).isneginf(mask.data)

def _clear_padding(x: Tensor, padding: TensorData) -> Tensor:
    # Clear nonfinite padding before projections and their backward passes.
    bad = padding[..., None] & ~get_xp(x.data).isfinite(x.data)
    return where(bad, x.dtype.type(0), x, device=x.device)

def _attention_mask(mask: Tensor | TensorData, scores: Tensor) -> Tensor:
    mask = _mask_tensor(mask, scores, "attn_mask")
    batch, heads, query_len, key_len = scores.shape

    if mask.shape == (batch * heads, query_len, key_len):
        mask = reshape_op(mask, scores.shape)
    elif mask.shape != (query_len, key_len):
        raise ValueError("attn_mask must have shape (query_len, key_len) or (batch * heads, query_len, key_len).")
    if mask.dtype.kind not in "bf":
        raise TypeError("attn_mask must be boolean or floating-point.")

    return mask

def _apply_mask(scores: Tensor, mask: Tensor) -> Tensor:
    if mask.dtype.kind == "b":
        return where(mask, scores.dtype.type(float("-inf")), scores, device=scores.device)

    return add(scores, mask, dtype=scores.dtype)

###
###
###

class MultiheadAttention(BaseLayer):
    """
    Apply scaled dot-product attention with trainable projections.

    Parameters
    ----------
    embed_dim : int
        Input and output width.
    num_heads : int
        Head count. Must divide embed_dim.
    bias : bool, optional
        Add a bias to each projection.
    """

    def __init__(
        self, embed_dim: int, num_heads: int, bias: bool = True,
        name: str = "multihead_attention", training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)

        ###

        if not isinstance(embed_dim, Integral) or isinstance(embed_dim, bool) or embed_dim <= 0:
            raise ValueError("embed_dim must be a positive integer.")

        if not isinstance(num_heads, Integral) or isinstance(num_heads, bool) or num_heads <= 0:
            raise ValueError("num_heads must be a positive integer.")

        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads.")

        ###

        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.bias = bias

        self.q_weight = self.k_weight = self.v_weight = self.out_weight = None
        self.q_bias = self.k_bias = self.v_bias = self.out_bias = None

    def __call__(
        self, query: Tensor, key: Tensor | None = None, value: Tensor | None = None,
        *, attn_mask: Tensor | TensorData | None = None,
        key_padding_mask: Tensor | TensorData | None = None, is_causal: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """
        Attend to keys and combine values.

        Parameters
        ----------
        query : Tensor
            Queries of shape (batch, query_len, embed_dim).
        key, value : Tensor, optional
            Keys and values of shape (batch, key_len, embed_dim).
            Key defaults to query. Value defaults to key.
        attn_mask : Tensor or array, optional
            Shape (query_len, key_len) or (batch * num_heads, query_len, key_len).
        key_padding_mask : Tensor or array, optional
            Shape (batch, key_len).
        is_causal : bool, optional
            Block keys after each query position.

        Returns
        -------
        Tensor
            Output of shape (batch, query_len, embed_dim).

        Notes
        -----
        Boolean masks block True positions. Float masks add to logits.
        Nonfinite values at blocked padding positions are treated as zero.
        Fully masked rows contribute zeros before the output projection.
        """
        if not self.built:
            raise AttributeError("Build MultiheadAttention before calling it.")

        key = query if key is None else key
        value = key if value is None else value
        device = self.q_weight.device

        for name, tensor in (("query", query), ("key", key), ("value", value)):
            if tensor.ndim != 3 or tensor.shape[-1] != self.embed_dim:
                raise ValueError(f"{name} must have shape (batch, length, {self.embed_dim}).")

            if tensor.dtype.kind != "f":
                raise TypeError(f"{name} must be floating-point.")

            if tensor.device != device or (
                device == "cuda" and tensor.data.device != self.q_weight.data.device
            ):
                raise ValueError(f"{name} must be on the attention device.")

        batch, query_len, _ = query.shape
        key_len = key.shape[1]

        if key.shape[0] != batch or value.shape[:2] != (batch, key_len):
            raise ValueError("Query, key, and value must share a batch size. Key and value must share a length.")

        xp = get_xp(query.data)
        with query.data.device if device == "cuda" else nullcontext():
            if key_padding_mask is not None:
                key_padding_mask, padding = _padding_mask(key_padding_mask, key)
                clean_key = _clear_padding(key, padding)

                if query is key:
                    query = clean_key

                value = clean_key if value is key else _clear_padding(value, padding)
                key = clean_key

            q = self._project(query, self.q_weight, self.q_bias)
            k = self._project(key, self.k_weight, self.k_bias)
            v = self._project(value, self.v_weight, self.v_bias)

            q = multiply(q, q.dtype.type(self.head_dim**-0.5), dtype=q.dtype)
            scores = q @ k.transpose((0, 1, 3, 2))

            if attn_mask is not None:
                scores = _apply_mask(scores, _attention_mask(attn_mask, scores))

            if key_padding_mask is not None:
                scores = _apply_mask(scores, reshape_op(key_padding_mask, (batch, 1, 1, key_len)))

            if is_causal:
                blocked = xp.arange(key_len) > xp.arange(query_len)[:, None]
                scores = where(blocked, scores.dtype.type(float("-inf")), scores, device=device)

            if key_len and (attn_mask is not None or key_padding_mask is not None):
                blocked = xp.all(xp.isneginf(scores.data), axis=-1, keepdims=True)
                zero = scores.dtype.type(0)
                scores = where(blocked, zero, scores, device=device)
                weights = where(blocked, zero, _softmax(scores), device=device)
            else:
                weights = _softmax(scores) if key_len else scores

            combined = (weights @ v).transpose((0, 2, 1, 3))
            combined = reshape_op(combined, (batch, query_len, self.embed_dim))
            return linear_op(combined, self.out_weight, self.out_bias)

    def _project(self, x: Tensor, weight: Tensor, bias: Tensor | None) -> Tensor:
        output = linear_op(x, weight, bias)
        return reshape_op(output, (*x.shape[:2], self.num_heads, self.head_dim)).transpose((0, 2, 1, 3))

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        """Create query, key, value, and output projections."""
        self.compute_output_shape(input_shape)

        width = self.embed_dim
        weight = GlorotUniform()
        self.q_weight, self.k_weight, self.v_weight, self.out_weight = (
            weight((width, width), device=device, requires_grad=True) for _ in range(4)
        )

        bias = Zeros()
        self.q_bias, self.k_bias, self.v_bias, self.out_bias = (
            bias((width,), device=device, requires_grad=True) if self.bias else None for _ in range(4)
        )
        self.built = True

    def compute_output_shape(self, input_shape: Shape, **kwargs: Any) -> Shape:
        """Return the sample shape (length, embed_dim)."""
        if len(input_shape) != 2 or input_shape[-1] != self.embed_dim:
            raise ValueError(f"Input sample shape must be (length, {self.embed_dim}).")

        return input_shape
