from typing import Any

from .base_layer import BaseLayer
from depthtensor import Tensor, Shape, Device, add
from ..typing import InitializerLike
from ..initializers import GlorotUniform, Zeros

###
###
###

class LinearFunc:
    """Compute an affine transformation."""
    def __call__(self, x: Tensor, w: Tensor, b: Tensor | None = None) -> Tensor:
        """
        Compute x @ w + b.

        Parameters
        ----------
        x : Tensor
            Input of shape (..., in_features).
        w : Tensor
            Weights of shape (in_features, units).
        b : Tensor or None, optional
            Bias of shape (units,).

        Returns
        -------
        Tensor
            Output of shape (..., units).
        """
        y = x @ w
        return y if b is None else add(y, b, dtype=y.dtype)

###
###
###

linear_op = LinearFunc()

class Linear(BaseLayer):
    """
    Apply an affine transformation to the last axis.
    """

    def __init__(
        self,
        units: int,
        weight_initializer: InitializerLike = GlorotUniform(),
        bias_initializer: InitializerLike = Zeros(),
        name: str = "linear",
        training: bool = True,
    ) -> None:
        """
        Set the output width and initializers.

        Parameters
        ----------
        units : int
            Output feature count.
        weight_initializer : InitializerLike, optional
            Weight initializer.
        bias_initializer : InitializerLike, optional
            Bias initializer.
        name : str, optional
            Layer name.
        training : bool, optional
            Initial training mode.
        """
        super().__init__(name=name, training=training)

        self.units = units
        self.w: Tensor | None = None
        self.b: Tensor | None = None

        self.weight_initializer = weight_initializer
        self.bias_initializer = bias_initializer

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        """
        Apply the affine transformation.

        Parameters
        ----------
        X : Tensor
            Input of shape (..., in_features).

        Returns
        -------
        Tensor
            Output of shape (..., units).
        """
        if self.w is None:
            raise AttributeError("Build Linear before calling it.")

        return linear_op(X, self.w, self.b)

    def build(
        self,
        input_shape: Shape,
        device: Device,
        **kwargs: Any,
    ) -> None:
        """
        Create the weights and bias.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (..., in_features).
        device : Device
            Tensor device.
        """
        self.w = self.weight_initializer(
            shape=(input_shape[-1], self.units), device=device, requires_grad=True
        )
        self.b = self.bias_initializer(
            shape=(self.units,), device=device, requires_grad=True
        )
        self.built = True

    def compute_output_shape(
        self, input_shape: tuple[int, ...], **kwargs
    ) -> tuple[int, ...]:
        """
        Replace the last dimension with units.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (..., in_features).

        Returns
        -------
        tuple[int, ...]
            Output sample shape (..., units).
        """
        if self.w is not None and input_shape[-1] != self.w.shape[0]:
            raise ValueError("Input features must match the Linear weights.")

        return input_shape[:-1] + (self.units,)
