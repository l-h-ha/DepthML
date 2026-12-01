from collections.abc import Callable
from typing import Any

from .base_activation import BaseActivation
from ..utils import get_xp
from ..utils._grad import is_grad_enabled

from depthtensor import Function, Tensor, TensorData, where
from depthtensor._core.utils import _accumulate_operand_grad

###
###
###

def _link_activation(
    y: Tensor, x: Tensor, backward: Callable[[TensorData], TensorData]
) -> None:
    if not x.requires_grad:
        return

    version = x._version

    def grad_fn() -> None:
        if not x.requires_grad:
            return

        if x._version != version:
            raise RuntimeError("A saved operand was modified by an in-place operation.")

        if y.grad is None:
            y.zero_grad()

        _accumulate_operand_grad(x, backward(y.grad))

    y.prev = (x,)
    y.grad_fn = grad_fn

###
###
###

class ReLUFunc(Function):
    """
    Apply `max(x, 0)` element-wise.
    """

    def link(self, y: Tensor, x: Tensor) -> None:
        xp = get_xp(x.data)
        _link_activation(y, x, lambda grad: xp.where(x.data > 0, grad, 0))

    def __call__(self, x: Tensor) -> Tensor:
        """
        Apply ReLU.

        Parameters
        ----------
        x : Tensor
            Input tensor.

        Returns
        -------
        Tensor
            Nonnegative values.
        """
        xp = get_xp(x.data)
        y_data = xp.maximum(x.data, 0)
        y = Tensor(y_data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

        if y.requires_grad:
            self.link(y, x)

        return y

class LeakyReLUFunc(Function):
    """
    Scale nonpositive inputs by `alpha`.
    """

    def link(self, y: Tensor, x: Tensor, alpha: float) -> None:
        xp = get_xp(x.data)
        _link_activation(y, x, lambda grad: xp.where(x.data > 0, grad, alpha * grad))

    def __call__(
        self, x: Tensor, alpha: float = 0.01, differentiate: bool = False
    ) -> Tensor:
        """
        Apply Leaky ReLU.

        Parameters
        ----------
        x : Tensor
            Input tensor.
        alpha : float, optional
            Slope for nonpositive inputs.
        differentiate : bool, optional
            Unused.

        Returns
        -------
        Tensor
            Activated values.
        """
        xp = get_xp(x.data)
        y_data = xp.where(x.data > 0, x.data, alpha * x.data)
        y = Tensor(y_data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

        if y.requires_grad:
            self.link(y, x, alpha)

        return y

class ELUFunc(Function):
    """
    Apply `alpha * expm1(x)` to nonpositive inputs.
    """

    def link(self, y: Tensor, x: Tensor, alpha: float) -> None:
        xp = get_xp(x.data)

        def backward(grad: TensorData) -> TensorData:
            scale = alpha * xp.exp(xp.minimum(x.data, 0))
            return xp.where(x.data > 0, grad, scale * grad)

        _link_activation(y, x, backward)

    def __call__(
        self, x: Tensor, alpha: float = 1.0, differentiate: bool = False
    ) -> Tensor:
        """
        Apply ELU.

        Parameters
        ----------
        x : Tensor
            Input tensor.
        alpha : float, optional
            Scale for nonpositive inputs.
        differentiate : bool, optional
            Unused.

        Returns
        -------
        Tensor
            Activated values.
        """
        xp = get_xp(x.data)
        negative = alpha * xp.expm1(xp.minimum(x.data, 0))
        y_data = xp.where(x.data > 0, x.data, negative)
        y = Tensor(y_data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

        if y.requires_grad:
            self.link(y, x, alpha)

        return y

relu_op = ReLUFunc()
leaky_relu_op = LeakyReLUFunc()
elu_op = ELUFunc()

def _sigmoid(x: Tensor) -> Tensor:
    xp = get_xp(x.data)
    data = x.data if x.dtype.kind == "f" else x.data.astype(xp.float64)
    exp_x = xp.exp(-xp.abs(data))
    denom = 1 + exp_x
    y_data = xp.where(data >= 0, 1, exp_x) / denom
    y = Tensor(y_data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

    if y.requires_grad:
        _link_activation(y, x, lambda grad: grad * exp_x / (denom**2))

    return y

def _tanh(x: Tensor) -> Tensor:
    xp = get_xp(x.data)
    data = xp.tanh(x.data)
    y = Tensor(data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

    if y.requires_grad:
        _link_activation(y, x, lambda grad: grad * (1 - data**2))

    return y

def _gelu(x: Tensor) -> Tensor:
    # The tanh term saturates before the cubic can overflow.
    z = x.clip(-10.0, 10.0)
    inner = 0.7978845608 * (z + 0.044715 * (z**3))
    values = 0.5 * z * (1.0 + _tanh(inner))
    return where(x > 10.0, x, values, device=x.device)

def _softmax(x: Tensor, axis: int = -1) -> Tensor:
    xp = get_xp(x.data)
    dtype = x.dtype if x.dtype.kind == "f" else xp.dtype("float64")
    work_dtype = xp.float32 if dtype.name == "float16" else dtype
    data = x.data.astype(work_dtype, copy=False)

    exps = xp.exp(data - xp.max(data, axis=axis, keepdims=True))
    probs = exps / xp.sum(exps, axis=axis, keepdims=True)
    y_data = probs.astype(dtype, copy=False)
    y = Tensor(y_data, requires_grad=x.requires_grad and is_grad_enabled(), device=x.device)

    if y.requires_grad:
        def backward(grad: TensorData) -> TensorData:
            weighted = grad * probs
            return weighted - probs * xp.sum(weighted, axis=axis, keepdims=True)

        _link_activation(y, x, backward)

    return y

###
###
###

class Sigmoid(BaseActivation):
    """
    Apply `1 / (1 + exp(-x))` element-wise.
    """

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return _sigmoid(X)

class Tanh(BaseActivation):
    """
    Apply the hyperbolic tangent element-wise.
    """

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return _tanh(X)

class ReLU(BaseActivation):
    """
    Apply `max(x, 0)` element-wise.
    """

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return relu_op(X)

class LeakyReLU(BaseActivation):
    """
    Scale nonpositive inputs by `alpha`.

    Parameters
    ----------
    alpha : float, optional
        Slope for nonpositive inputs.
    name : str, optional
        Layer name.
    """

    def __init__(self, alpha: float = 0.01, name: str = "leaky_relu") -> None:
        super().__init__(name)
        self.alpha = alpha

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return leaky_relu_op(X, alpha=self.alpha)

class ELU(BaseActivation):
    """
    Apply `alpha * expm1(x)` to nonpositive inputs.

    Parameters
    ----------
    alpha : float, optional
        Scale for nonpositive inputs.
    name : str, optional
        Layer name.
    """

    def __init__(self, alpha: float = 1.0, name: str = "elu") -> None:
        super().__init__(name)
        self.alpha = alpha

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return elu_op(X, alpha=self.alpha)

class GELU(BaseActivation):
    """
    Apply the tanh approximation of GELU element-wise.
    """

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return _gelu(X)

class Softmax(BaseActivation):
    """
    Normalize exponents along an axis.

    Parameters
    ----------
    axis : int, optional
        Axis to normalize.
    name : str, optional
        Layer name.
    """

    def __init__(self, axis: int = -1, name: str = "softmax") -> None:
        super().__init__(name)
        self.axis = axis

    def __call__(self, X: Tensor, **kwargs: Any) -> Tensor:
        return _softmax(X, axis=self.axis)

__all__ = ["Sigmoid", "Tanh", "ReLU", "LeakyReLU", "ELU", "GELU", "Softmax"]
