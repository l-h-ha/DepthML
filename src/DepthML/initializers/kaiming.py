from typing import Literal, TypeAlias
from depthtensor.typing import Shape, Device
from .base_initializer import BaseInitializer
from depthtensor import Tensor, uniform, randn, DTypeLike, float32
import numpy as np

FanMode: TypeAlias = Literal["fan_in", "fan_out"]

###
###
###

class KaimingUniform(BaseInitializer):
    """
    Draw uniform weights scaled for a rectifier.
    """

    def __init__(
        self,
        a: float = 0,
        mode: FanMode = "fan_in",
        name: str = "kaiming_uniform",
    ) -> None:
        """
        Set the negative slope and weight fan.

        Parameters
        ----------
        a : float, optional
            Negative slope of the following rectifier.
        mode : {'fan_in', 'fan_out'}, optional
            Fan to scale by. Defaults to 'fan_in'.
        name : str, optional
            Initializer name.
        """
        super().__init__(name)
        if mode not in ("fan_in", "fan_out"):
            raise ValueError("mode must be 'fan_in' or 'fan_out'.")

        self.a = a
        self.mode = mode

    def __call__(
        self,
        shape: Shape,
        device: Device,
        requires_grad: bool,
        dtype: DTypeLike = float32,
    ) -> Tensor:
        """
        Initialize uniformly distributed weights.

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
        fan_in, fan_out = self.compute_fans(shape)
        fan = fan_in if self.mode == "fan_in" else fan_out
        gain = np.sqrt(2.0 / (1 + self.a**2))
        std = gain / np.sqrt(fan)
        limit = np.sqrt(3.0) * std

        return uniform(
            low=-limit,
            high=limit,
            size=shape,
            device=device,
            requires_grad=requires_grad,
            dtype=dtype,
        )

class KaimingNormal(BaseInitializer):
    """
    Draw normal weights scaled for a rectifier.
    """

    def __init__(
        self,
        a: float = 0,
        mode: FanMode = "fan_in",
        name: str = "kaiming_normal",
    ) -> None:
        """
        Set the negative slope and weight fan.

        Parameters
        ----------
        a : float, optional
            Negative slope of the following rectifier.
        mode : {'fan_in', 'fan_out'}, optional
            Fan to scale by. Defaults to 'fan_in'.
        name : str, optional
            Initializer name.
        """
        super().__init__(name)
        if mode not in ("fan_in", "fan_out"):
            raise ValueError("mode must be 'fan_in' or 'fan_out'.")

        self.a = a
        self.mode = mode

    def __call__(
        self,
        shape: Shape,
        device: Device,
        requires_grad: bool,
        dtype: DTypeLike = float32,
    ) -> Tensor:
        """
        Initialize normally distributed weights.

        Parameters
        ----------
        shape : Shape
            Output shape.
        device : Device
            Tensor device.
        requires_grad : bool
            Track gradients for the new tensor.
        dtype : DTypeLike, optional
            Output dtype (float16, float32, or float64).

        Returns
        -------
        Tensor
            Initialized tensor.
        """
        fan_in, fan_out = self.compute_fans(shape)
        fan = fan_in if self.mode == "fan_in" else fan_out
        sample_dtype = float32 if np.dtype(dtype) == np.float16 else dtype
        gain = np.sqrt(2.0 / (1 + self.a**2), dtype=sample_dtype)
        std = gain / np.sqrt(fan, dtype=sample_dtype)

        result = randn(*shape, device=device, requires_grad=requires_grad, dtype=sample_dtype)
        result.data *= std
        if sample_dtype != dtype:
            result.data = result.data.astype(dtype)

        return result

HeNormal = KaimingNormal
HeUniform = KaimingUniform
