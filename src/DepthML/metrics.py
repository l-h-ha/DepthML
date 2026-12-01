from contextlib import nullcontext
from operator import index

import numpy as np
from depthtensor import Tensor, TensorLike

from .losses.mean_squared_error import _integer_difference
from .utils.get_xp import get_xp

###
###
###

def _metric_arrays(y_true, y_pred):
    y_true = y_true.data if isinstance(y_true, Tensor) else y_true
    y_pred = y_pred.data if isinstance(y_pred, Tensor) else y_pred
    xp = get_xp(y_true)

    if xp is not get_xp(y_pred) or (xp is not np and y_true.device != y_pred.device):
        raise ValueError("Targets and predictions must be on the same device.")

    return xp.asarray(y_true), xp.asarray(y_pred), xp

def accuracy(y_true: TensorLike, y_pred: TensorLike, *, ignore_index: int | None = None) -> float:
    """
    Return the fraction of labels predicted correctly.

    Parameters
    ----------
    y_true : TensorLike
        Integer or Boolean labels.
    y_pred : TensorLike
        Labels of the same shape, or scores with a final class axis.
    ignore_index : int, optional
        Skip targets with this label.

    Returns
    -------
    float
        Accuracy from 0 to 1.

    Raises
    ------
    ValueError
        Shapes or devices differ, or no labels remain.
    """
    y_true, y_pred, xp = _metric_arrays(y_true, y_pred)

    if not y_true.size:
        raise ValueError("Accuracy needs at least one label.")

    if y_true.dtype.kind not in "biu":
        raise TypeError("Targets must be integer or Boolean labels.")

    if ignore_index is not None:
        ignore_index = index(ignore_index)

    with y_true.device if xp is not np else nullcontext():
        if y_pred.shape == y_true.shape:
            if y_pred.dtype.kind not in "biu":
                raise TypeError("Predicted labels must be integers or Booleans.")
        elif y_pred.ndim == y_true.ndim + 1 and y_pred.shape[:-1] == y_true.shape:
            if y_pred.dtype.kind not in "fiu":
                raise TypeError("Class scores must be real numbers.")

            if not y_pred.shape[-1]:
                raise ValueError("Class scores must include at least one class.")

            y_pred = y_pred.argmax(axis=-1)
        else:
            raise ValueError("Predictions must match the target shape, with an extra axis for class scores.")

        if xp.result_type(y_true.dtype, y_pred.dtype).kind == "f":
            # Mixed 64-bit integer types would compare as float64.
            correct = y_true.astype("uint64", copy=False) == y_pred.astype("uint64", copy=False)
            correct &= (y_true >= 0) & (y_pred >= 0)
        else:
            correct = y_true == y_pred

        if ignore_index is not None:
            dtype = np.dtype("uint8") if y_true.dtype.kind == "b" else y_true.dtype
            limits = np.iinfo(dtype)

            if limits.min <= ignore_index <= limits.max:
                correct = correct[y_true != ignore_index]

        if not correct.size:
            raise ValueError("Accuracy needs at least one label.")

        return float(correct.mean())

def _regression_error(y_true, y_pred, *, squared):
    y_true, y_pred, xp = _metric_arrays(y_true, y_pred)

    if y_true.shape != y_pred.shape:
        raise ValueError("Targets and predictions must have the same shape.")

    if not y_true.size:
        raise ValueError("Error metrics need at least one value.")

    if y_true.dtype.kind not in "bifu" or y_pred.dtype.kind not in "bifu":
        raise TypeError("Targets and predictions must be real numbers.")

    with y_true.device if xp is not np else nullcontext():
        if y_true.dtype.kind in "biu" and y_pred.dtype.kind in "biu":
            diff = _integer_difference(Tensor(y_true), Tensor(y_pred)).data.astype("float64", copy=False)
        else:
            dtype = xp.result_type(y_true.dtype, y_pred.dtype, xp.float64)
            diff = xp.subtract(y_true, y_pred, dtype=dtype)

        error = xp.square(diff) if squared else xp.abs(diff)
        return float(error.mean())

def mae(y_true: TensorLike, y_pred: TensorLike) -> float:
    """
    Return the mean absolute error.

    Parameters
    ----------
    y_true, y_pred : TensorLike
        Targets and predictions with the same shape and device.
    """
    return _regression_error(y_true, y_pred, squared=False)

def mse(y_true: TensorLike, y_pred: TensorLike) -> float:
    """
    Return the mean squared error.

    Parameters
    ----------
    y_true, y_pred : TensorLike
        Targets and predictions with the same shape and device.
    """
    return _regression_error(y_true, y_pred, squared=True)
