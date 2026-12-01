from typing import Any
from .base_layer import BaseLayer
from depthtensor import Shape, Device, Tensor, Function
from depthtensor._core.storage import _shares_storage
from ..utils import get_xp
from ..utils._grad import is_grad_enabled

import math

###
###
###

class FlattenFunc(Function):
    """
    Flatten all axes after the batch axis.
    """

    def link(self, y: Tensor, x: Tensor) -> None:
        """
        Reshape the output gradient to the input shape.

        Parameters
        ----------
        y, x : Tensor
            Output and input tensors.
        """
        original_shape = x.shape

        x._link_transform_backward(y, lambda grad: grad.reshape(original_shape))

    def __call__(self, x: Tensor, differentiate: bool = True) -> Tensor:
        """
        Flatten each sample into contiguous storage.

        Parameters
        ----------
        x : Tensor
            Input of shape (N, ...).
        differentiate : bool, optional
            Connect the output to the input for backpropagation.

        Returns
        -------
        Tensor
            Output of shape (N, out_features).
        """
        data = get_xp(x.data).ascontiguousarray(x.data)
        out_data = data.reshape(x.shape[0], math.prod(x.shape[1:]))

        y = Tensor(out_data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)
        if _shares_storage(x.data, y.data):
            y._version_counter = x._version_counter

        if y.requires_grad and differentiate:
            self.link(y, x)

        return y

###
###
###

flatten_op = FlattenFunc()

class Flatten(BaseLayer):
    """
    Flatten each sample, preserving the batch axis.
    """

    def __init__(self, name: str = "layer", training: bool = True) -> None:
        """
        Create a flattening layer.

        Parameters
        ----------
        name : str, optional
            Layer name.
        training : bool, optional
            Initial training mode.
        """
        super().__init__(name=name, training=training)

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Flatten each sample.

        Parameters
        ----------
        X : Tensor
            Input of shape (N, ...).

        Returns
        -------
        Tensor
            Output of shape (N, out_features).
        """
        return flatten_op(X)

    def build(self, input_shape: Shape, device: Device, **kwargs: Any) -> None:
        """
        Mark the layer as built.
        """
        self.built = True

    def compute_output_shape(self, input_shape: Shape, **kwargs: Any) -> Shape:
        """
        Multiply all sample dimensions.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (...).

        Returns
        -------
        tuple[int, ...]
            Output sample shape (out_features,).
        """
        return (math.prod(input_shape),)
