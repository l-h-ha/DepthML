from math import sqrt as scalar_sqrt

from .base_layer import BaseLayer
from ..typing import tensor_types, InitializerLike
from ..initializers import Ones, Zeros
from ..utils import get_xp
from ..utils._mean import _stable_mean
from ..utils._reshape import reshape_op
from depthtensor import Tensor, sqrt, subtract

###
###
###

class BatchNormalization(BaseLayer):
    """
    Normalize each feature, then apply scale and bias.

    Parameters
    ----------
    axis : int, optional
        Feature axis, including the batch axis in the numbering.
    momentum : float, optional
        Weight of the prior running statistics.
    epsilon : float, optional
        Value added to the variance before the square root.
    beta_initializer : InitializerLike, optional
        Bias initializer.
    gamma_initializer : InitializerLike, optional
        Scale initializer.
    moving_mean_initializer : InitializerLike, optional
        Running mean initializer.
    moving_variance_initializer : InitializerLike, optional
        Running variance initializer.
    name : str, optional
        Layer name.
    training : bool, optional
        Initial training mode.

    Notes
    -----
    Training updates the running statistics used for evaluation.
    """
    _buffer_names = ("moving_mean", "moving_variance")

    def __init__(
        self,
        axis: int = -1,
        momentum: float = 0.99,
        epsilon: float = 1e-3,
        beta_initializer: InitializerLike = Zeros(),
        gamma_initializer: InitializerLike = Ones(),
        moving_mean_initializer: InitializerLike = Zeros(),
        moving_variance_initializer: InitializerLike = Ones(),
        name: str = "batch_normalization",
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)
        self.axis = axis
        self.momentum = momentum
        self.epsilon = epsilon
        self.beta_initializer = beta_initializer
        self.gamma_initializer = gamma_initializer
        self.moving_mean_initializer = moving_mean_initializer
        self.moving_variance_initializer = moving_variance_initializer

        self.gamma: Tensor | None = None
        self.beta: Tensor | None = None
        self.moving_mean: Tensor | None = None
        self.moving_variance: Tensor | None = None

    def build(self, input_shape: tensor_types.Shape, device: tensor_types.Device, **kwargs) -> None:
        """
        Create the parameters and running statistics.

        Parameters
        ----------
        input_shape : tuple[int, ...]
            Sample shape without the batch axis.
        device : Device
            Tensor device.
        """
        ndim = len(input_shape) + 1
        axis = self.axis if self.axis >= 0 else ndim + self.axis

        if axis == 0:
            raise ValueError("BatchNormalization cannot be applied to the batch axis (0).")

        if not 0 < axis < ndim:
            raise ValueError(f"BatchNormalization axis {self.axis} is out of range.")

        shape = (input_shape[axis - 1],)
        self.gamma = self.gamma_initializer(shape=shape, device=device, requires_grad=True)
        self.beta = self.beta_initializer(shape=shape, device=device, requires_grad=True)

        self.moving_mean = self.moving_mean_initializer(
            shape=shape, device=device, requires_grad=False
        )

        self.moving_variance = self.moving_variance_initializer(
            shape=shape, device=device, requires_grad=False
        )

        self.built = True

    def _check_features(self, input_shape: tensor_types.Shape) -> int:
        ndim = len(input_shape) + 1
        axis = self.axis if self.axis >= 0 else ndim + self.axis

        if not 0 < axis < ndim:
            raise ValueError(f"BatchNormalization axis {self.axis} must select a feature axis.")

        if self.gamma is not None and input_shape[axis - 1] != self.gamma.shape[0]:
            raise ValueError("Input feature count must match BatchNormalization weights.")

        return axis

    def __call__(self, X: Tensor, **kwargs) -> Tensor:
        """
        Normalize features using batch or running statistics.

        Parameters
        ----------
        X : Tensor
            Input including the batch axis.

        Returns
        -------
        Tensor
            Normalized tensor of the same shape.
        """
        ndim = X.ndim
        axis = self._check_features(X.shape[1:])
        reduction_axes = tuple(i for i in range(ndim) if i != axis)
        broadcast_shape = tuple(X.shape[axis] if i == axis else 1 for i in range(ndim))

        if self.training:
            n = X.size // X.shape[axis] if X.shape[axis] else 0

            if n == 0:
                raise ValueError("BatchNormalization requires a nonempty training input.")

            mean = _stable_mean(X, reduction_axes, keepdims=True)
            centered = X - mean

            # avoid overflowing the square sums
            scaled = centered / scalar_sqrt(n)
            var = (scaled * scaled).sum(axis=reduction_axes, keepdims=True)

            m_data = mean.data.reshape(self.moving_mean.shape)
            if X.dtype.kind == "f":
                m_data = m_data.astype(X.dtype, copy=False)

            v_data = var.data.reshape(self.moving_variance.shape)
            weight = (1 - self.momentum) * (n / (n - 1.0)) if n > 1 else 1 - self.momentum

            self.moving_mean.data = (
                self.momentum * self.moving_mean.data + (1 - self.momentum) * m_data
            )
            self.moving_variance.data = (
                self.momentum * self.moving_variance.data + weight * v_data
            )
        else:
            mean = reshape_op(self.moving_mean, broadcast_shape)
            var = reshape_op(self.moving_variance, broadcast_shape)
            dtype = get_xp(X.data).result_type(X.dtype, mean.dtype, var.dtype, type(self.epsilon))
            centered = subtract(X, mean, dtype=dtype)

        gamma_reshaped = reshape_op(self.gamma, broadcast_shape)
        beta_reshaped = reshape_op(self.beta, broadcast_shape)

        denom = sqrt(var + self.epsilon)
        x_norm = centered / denom
        return gamma_reshaped * x_norm + beta_reshaped

    def compute_output_shape(self, input_shape: tuple[int, ...], **kwargs) -> tuple[int, ...]:
        """
        Return the input sample shape.
        """
        self._check_features(input_shape)
        return input_shape
