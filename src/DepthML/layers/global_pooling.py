from typing import Any, Tuple
from .base_layer import BaseLayer
from ..typing import tensor_types
from ..utils._mean import _stable_mean
from depthtensor import Tensor

###
###
###

class GlobalAveragePooling2D(BaseLayer):
    """
    Average the spatial axes of NCHW inputs.
    """

    def __init__(
        self, name: str = "global_average_pooling_2d", training: bool = True
    ) -> None:
        """
        Create a global average pooling layer.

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
        Average over height and width.

        Parameters
        ----------
        X : Tensor
            Input of shape (N, C, H, W).

        Returns
        -------
        Tensor
            Output of shape (N, C).
        """
        if X.dtype.kind != "f" or X.ndim < 4:
            return X.mean(axis=(2, 3))

        return _stable_mean(X, (2, 3), dtype=X.dtype)

    def build(
        self,
        input_shape: Tuple[int, ...],
        device: tensor_types.Device,
        **kwargs: Any,
    ) -> None:
        """
        Mark the layer as built.
        """
        self.built = True

    def compute_output_shape(
        self, input_shape: Tuple[int, ...], **kwargs
    ) -> Tuple[int, ...]:
        """
        Drop height and width.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape (C, H, W).

        Returns
        -------
        tuple[int, ...]
            Output sample shape (C,).
        """
        return (input_shape[0],)
