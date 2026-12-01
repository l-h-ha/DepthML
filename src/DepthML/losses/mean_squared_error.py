from contextvars import ContextVar
from typing import Any

from .base_loss import BaseLoss
from ..enums import Reduction
from ..utils._reshape import reshape_op

from depthtensor import DEVICE_MISMATCH_MSG, DeviceMismatch, Tensor, subtract

###
###
###

_evaluation_batch_size: ContextVar[int | None] = ContextVar("depthml_evaluation_batch_size", default=None)

def _expand_samples(tensor: Tensor, ndim: int) -> Tensor:
    axes = (1,) * (ndim - tensor.ndim)
    return reshape_op(tensor, (tensor.shape[0], *axes, *tensor.shape[1:]))

def _integer_difference(y_true: Tensor, y_pred: Tensor) -> Tensor:
    size = max(y_true.dtype.itemsize, y_pred.dtype.itemsize)
    if size < 8:
        return subtract(y_true, y_pred, dtype="int64" if size < 4 else "float64")

    if y_true.device != y_pred.device:
        raise DeviceMismatch(DEVICE_MISMATCH_MSG)

    left = y_true.data.astype("int64" if y_true.dtype.kind == "i" else "uint64", copy=False)
    right = y_pred.data.astype("int64" if y_pred.dtype.kind == "i" else "uint64", copy=False)

    high = (left >> 32).astype("float64") - (right >> 32).astype("float64")
    low = (left & 0xFFFFFFFF).astype("float64") - (right & 0xFFFFFFFF).astype("float64")
    return Tensor(high * 2**32 + low, device=y_pred.device)

###
###
###

class MeanSquaredError(BaseLoss):
    """
    Square the difference between targets and predictions.

    Parameters
    ----------
    name : str, optional
        Loss name.
    reduction : Reduction, optional
        Sum, mean, or no reduction over the squared differences.
    training : bool, optional
        Training mode.
    """

    def __init__(
        self,
        name: str = "mean_squared_error",
        reduction: Reduction = Reduction.MEAN,
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)
        self.reduction = reduction

    def compute_output_shape(
        self, input_shape: tuple[int, ...], **kwargs: Any
    ) -> tuple[int, ...]:
        if self.reduction == Reduction.NONE:
            return input_shape

        return ()

    def __call__(self, y_true: Tensor, y_pred: Tensor) -> Tensor:
        """
        Compute squared error.

        Parameters
        ----------
        y_true : Tensor
            Target values.
        y_pred : Tensor
            Predictions. Must broadcast with `y_true`.

        Returns
        -------
        Tensor
            Scalar loss or element-wise errors.
        """
        batch_size = _evaluation_batch_size.get()
        if (
            batch_size is not None
            and y_true.ndim > 0
            and y_pred.ndim > 0
            and y_true.shape[0] == y_pred.shape[0] == batch_size
        ):
            if y_true.ndim < y_pred.ndim:
                y_true = _expand_samples(y_true, y_pred.ndim)
            elif y_pred.ndim < y_true.ndim:
                y_pred = _expand_samples(y_pred, y_true.ndim)

        if y_true.dtype.kind in "biu" and y_pred.dtype.kind in "biu":
            diff = _integer_difference(y_true, y_pred)
        else:
            diff = y_true - y_pred

        raw_loss = diff**2

        if self.reduction == Reduction.MEAN:
            loss = raw_loss.mean()
        elif self.reduction == Reduction.SUM:
            loss = raw_loss.sum()
        elif self.reduction == Reduction.NONE:
            loss = raw_loss
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")

        loss._loss_reduction = self.reduction
        return loss
