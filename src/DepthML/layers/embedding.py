from operator import index
from typing import Any

import numpy as np
from depthtensor import DEVICE_MISMATCH_MSG, Device, DeviceMismatch, Shape, Tensor, randn, where

from .base_layer import BaseLayer

###
###
###

class Embedding(BaseLayer):
    """
    Look up a vector for each integer index.

    Parameters
    ----------
    num_embeddings : int
        Number of rows in the lookup table.
    embedding_dim : int
        Width of each row.
    padding_idx : int or None, optional
        Row initialized to zero and skipped in backward. Negative values count from the end.
    name : str, optional
        Layer name.
    training : bool, optional
        Initial training mode.
    """
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        padding_idx: int | None = None,
        name: str = "embedding",
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)

        self.num_embeddings = index(num_embeddings)
        self.embedding_dim = index(embedding_dim)

        if self.num_embeddings <= 0 or self.embedding_dim <= 0:
            raise ValueError("num_embeddings and embedding_dim must be positive.")

        if padding_idx is not None:
            padding_idx = index(padding_idx)

            if not -self.num_embeddings <= padding_idx < self.num_embeddings:
                raise ValueError("padding_idx is out of range.")

            padding_idx %= self.num_embeddings

        self.padding_idx = padding_idx
        self.weight: Tensor | None = None

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        """Create the lookup table with standard normal values."""

        weight = randn(
            self.num_embeddings, self.embedding_dim, dtype=np.float32,
            device=device, requires_grad=True,
        )

        if self.padding_idx is not None:
            weight[self.padding_idx] = 0

        self.weight = weight
        self.built = True

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Look up rows of the embedding table.

        Parameters
        ----------
        X : Tensor
            Integer indices in [0, num_embeddings).

        Returns
        -------
        Tensor
            Embeddings of shape (..., embedding_dim).
        """
        if self.weight is None:
            raise AttributeError("Build Embedding before calling it.")

        if X.device != self.weight.device:
            raise DeviceMismatch(DEVICE_MISMATCH_MSG)

        if X.dtype.kind not in "iu":
            raise TypeError("Embedding indices must be integers.")

        indices = X.data.astype(np.int64, copy=False)
        if indices.size and bool(((indices < 0) | (indices >= self.num_embeddings)).any()):
            raise IndexError("Embedding index is out of range.")

        y = self.weight[indices]
        if self.padding_idx is None or not y.requires_grad:
            return y

        mask = (indices != self.padding_idx)[..., None]
        return where(mask, y, y.data)

    def compute_output_shape(self, input_shape: Shape, **kwargs: Any) -> Shape:
        """Append the embedding width to the input shape."""
        return input_shape + (self.embedding_dim,)
