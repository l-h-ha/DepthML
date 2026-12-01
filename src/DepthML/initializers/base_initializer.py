from abc import abstractmethod
from ..typing import tensor_types

from depthtensor import Tensor

###
###
###

class BaseInitializer:
    """
    Base class for tensor initializers.
    """

    def __init__(self, name: str = "initializer") -> None:
        """
        Set the initializer name.

        Parameters
        ----------
        name : str, optional
            Initializer name. Defaults to initializer.
        """
        self.name = name

    @abstractmethod
    def __call__(
        self,
        shape: tensor_types.Shape,
        device: tensor_types.Device,
        requires_grad: bool,
    ) -> Tensor:
        """
        Initialize a tensor.

        Parameters
        ----------
        shape : Shape
            Output shape.
        device : Device
            Tensor device.
        requires_grad : bool
            Track gradients for the new tensor.

        Returns
        -------
        Tensor
            Initialized tensor.
        """
        raise NotImplementedError

    def compute_fans(self, shape: tensor_types.Shape) -> tuple[float, float]:
        """
        Compute the fan-in and fan-out for a weight shape.

        Parameters
        ----------
        shape : Shape
            Shape (in, out) for linear weights or (out, in, height, width) for filters.

        Returns
        -------
        tuple[float, float]
            Input and output channel counts times the filter area for convolution.
        """
        if len(shape) == 2:
            # linear Layer: (in, out)
            fan_in = shape[0]
            fan_out = shape[1]
        elif len(shape) == 4:
            # conv Layer: (out_channels, in_channels, kH, kW)
            # fan_in = in_channels * kH * kW
            # fan_out = out_channels * kH * kW
            size = shape[2] * shape[3]
            fan_in = shape[1] * size
            fan_out = shape[0] * size
        else:
            # fallback for 1D or other shapes
            fan_in = shape[0]
            fan_out = shape[0]

        return float(fan_in), float(fan_out)
