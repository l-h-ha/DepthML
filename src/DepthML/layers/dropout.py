from typing import Any
from .base_layer import BaseLayer
from ..typing import tensor_types
from ..utils import get_xp
from depthtensor import Tensor, multiply, where

###
###
###

class Dropout(BaseLayer):
    """
    Zero random elements during training.

    Notes
    -----
    Retained values are scaled by 1 / (1 - rate).
    """

    def __init__(
        self, rate: float = 0.5, name: str = "dropout", training: bool = True
    ) -> None:
        """
        Set the drop probability.

        Parameters
        ----------
        rate : float, optional
            Probability of zeroing an element, from 0 to 1.
        name : str, optional
            Layer name.
        training : bool, optional
            Initial training mode.
        """
        super().__init__(name=name, training=training)

        if not 0.0 <= rate <= 1.0:
            raise ValueError("rate must be between 0 and 1.")

        self.rate = rate

    def __call__(self, X: Tensor, **kwargs) -> Tensor:
        """
        Apply inverted dropout.

        Parameters
        ----------
        X : Tensor
            Input values.

        Returns
        -------
        Tensor
            Same shape as the input.
        """
        if not self.training or self.rate == 0.0:
            return X

        if self.rate == 1.0:
            return where(False, X, X.dtype.type(0), device=X.device)

        xp = get_xp(X.data)
        scale = 1.0 / (1.0 - self.rate)
        mask = xp.random.random(X.shape) >= self.rate
        values = where(mask, X, X.dtype.type(0), device=X.device)

        dtype = X.dtype if X.dtype.kind == "f" else xp.float64

        if dtype == xp.float16 and scale > float(xp.finfo(dtype).max):
            return multiply(values, scale, dtype=xp.float64, out=xp.empty_like(X.data))

        return multiply(values, scale, dtype=dtype)

    def build(
        self,
        input_shape: tuple[int, ...],
        device: tensor_types.Device,
        **kwargs: Any,
    ) -> None:
        """
        Mark the layer as built.
        """
        self.built = True

    def compute_output_shape(
        self, input_shape: tuple[int, ...], **kwargs
    ) -> tuple[int, ...]:
        """
        Return the input sample shape.
        """
        return input_shape
