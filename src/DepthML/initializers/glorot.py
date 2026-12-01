from depthtensor.typing import Shape, Device
from .base_initializer import BaseInitializer

from depthtensor import Tensor, uniform, randn, DTypeLike, float32

import numpy as np

###
###
###

class GlorotUniform(BaseInitializer):
    """
    Draw uniform weights with variance 2 / (fan_in + fan_out).
    """

    def __init__(self, name: str = "glorot_uniform") -> None:
        """
        Set the initializer name.

        Parameters
        ----------
        name : str, optional
            Initializer name. Defaults to glorot_uniform.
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
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        return uniform(
            low=-limit,
            high=limit,
            size=shape,
            device=device,
            requires_grad=requires_grad,
            dtype=dtype,
        )

class GlorotNormal(BaseInitializer):
    """
    Draw normal weights with variance 2 / (fan_in + fan_out).
    """

    def __init__(self, name: str = "glorot_normal") -> None:
        """
        Set the initializer name.

        Parameters
        ----------
        name : str, optional
            Initializer name. Defaults to glorot_normal.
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
        sample_dtype = float32 if np.dtype(dtype) == np.float16 else dtype
        std = np.sqrt(2.0 / (fan_in + fan_out), dtype=sample_dtype)

        result = randn(*shape, device=device, requires_grad=requires_grad, dtype=sample_dtype)
        result.data *= std
        if sample_dtype != dtype:
            result.data = result.data.astype(dtype)

        return result

XavierNormal = GlorotNormal
XavierUniform = GlorotUniform
