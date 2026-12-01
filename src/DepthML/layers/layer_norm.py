from collections.abc import Sequence
from math import isfinite, prod, sqrt as scalar_sqrt
from numbers import Integral
from operator import index
from typing import Any

import numpy as np
from depthtensor import Device, Shape, Tensor, add, divide, ones, sqrt, subtract, zeros

from .base_layer import BaseLayer
from ..utils._mean import _stable_mean

###
###
###

class LayerNorm(BaseLayer):
    """
    Normalize the last dimensions using each sample's statistics.

    Parameters
    ----------
    normalized_shape : int or sequence of int
        Sizes of the trailing dimensions to normalize.
    eps : float, optional
        Value added to the variance before the square root.
    elementwise_affine : bool, optional
        Learn a scale and bias for each normalized element.
    bias : bool, optional
        Learn a bias when elementwise_affine is enabled.
    name : str, optional
        Layer name.
    training : bool, optional
        Initial training mode.
    """
    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        eps: float = 1e-5,
        *,
        elementwise_affine: bool = True,
        bias: bool = True,
        name: str = "layer_norm",
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)
        if isinstance(normalized_shape, Integral):
            normalized_shape = (normalized_shape,)

        self.normalized_shape = tuple(index(size) for size in normalized_shape)
        if not self.normalized_shape or any(size <= 0 for size in self.normalized_shape):
            raise ValueError("normalized_shape must contain positive dimensions.")

        if not isfinite(eps) or eps < 0:
            raise ValueError("eps must be finite and nonnegative.")

        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self._use_bias = bias
        self.weight: Tensor | None = None
        self.bias: Tensor | None = None

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        """Check the input shape and create the affine parameters."""
        self.compute_output_shape(input_shape)
        if self.elementwise_affine:
            self.weight = ones(
                self.normalized_shape, dtype=np.float32, device=device, requires_grad=True
            )
            if self._use_bias:
                self.bias = zeros(
                    self.normalized_shape, dtype=np.float32, device=device, requires_grad=True
                )

        self.built = True

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Normalize the input using its mean and variance.

        Parameters
        ----------
        X : Tensor
            Floating-point input ending in normalized_shape.

        Returns
        -------
        Tensor
            Normalized input with the same shape and dtype.
        """
        if not self.built:
            raise AttributeError("Build LayerNorm before calling it.")

        self.compute_output_shape(X.shape)
        if X.dtype.kind != "f":
            raise TypeError("LayerNorm input must be floating-point.")

        axes = tuple(range(-len(self.normalized_shape), 0))
        dtype = np.result_type(X.dtype, np.float32)
        mean = _stable_mean(X, axes, keepdims=True, dtype=dtype)
        centered = subtract(X, mean, dtype=dtype)

        # Scale before squaring to keep the variance sum in range.
        scaled = divide(centered, scalar_sqrt(prod(self.normalized_shape)), dtype=dtype)
        var = (scaled * scaled).sum(axis=axes, keepdims=True)
        y = centered / sqrt(add(var, self.eps, dtype=dtype))

        if self.weight is not None:
            y = y * self.weight
        if self.bias is not None:
            y = y + self.bias

        return y if y.dtype == X.dtype else add(y, 0, dtype=X.dtype)

    def compute_output_shape(self, input_shape: Shape, **kwargs: Any) -> Shape:
        """Check the trailing dimensions and return the input shape."""
        if input_shape[-len(self.normalized_shape):] != self.normalized_shape:
            raise ValueError("LayerNorm input must end in normalized_shape.")

        return input_shape
