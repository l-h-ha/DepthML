from depthtensor.typing import Shape, Device
from .base_initializer import BaseInitializer

from depthtensor import Tensor, zeros, DTypeLike, float32

###
###
###

class Zeros(BaseInitializer):
    """
    Fill a tensor with zeros.
    """

    def __init__(self, name: str = "zeros") -> None:
        """
        Set the initializer name.

        Parameters
        ----------
        name : str, optional
            Initializer name. Defaults to zeros.
        """
        super().__init__(name)

    def __call__(
        self,
        shape: Shape,
        device: Device,
        requires_grad: bool,
        dtype: DTypeLike = float32,
    ) -> Tensor:
        """
        Initialize with zeros.

        Parameters
        ----------
        shape : Shape
            Output shape.
        device : Device
            Tensor device.
        requires_grad : bool
            Track gradients for the new tensor.
        dtype : DTypeLike, optional
            Output dtype.

        Returns
        -------
        Tensor
            Initialized tensor.
        """
        return zeros(
            shape=shape, device=device, requires_grad=requires_grad, dtype=dtype
        )
