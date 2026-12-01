from contextlib import nullcontext
from numbers import Integral

import numpy as np
from depthtensor import Shape, Tensor, TensorData

from .base_loss import BaseLoss
from .softmax_categorical_cross_entropy import _softmax_terms
from ..enums import Reduction
from ..utils import get_xp
from ..utils._grad import is_grad_enabled

###
###
###

class CrossEntropyLoss(BaseLoss):
    """
    Compute cross-entropy from logits and integer class labels.

    Parameters
    ----------
    reduction : Reduction, optional
        Average valid losses, sum them, or return one per label.
    ignore_index : int or None, optional
        Label to skip. Ignored labels contribute zero loss and gradient.
    name : str, optional
        Loss name.
    """
    def __init__(
        self,
        reduction: Reduction = Reduction.MEAN,
        *,
        ignore_index: int | None = None,
        name: str = "cross_entropy",
    ) -> None:
        super().__init__(name=name)
        if ignore_index is not None and (
            not isinstance(ignore_index, Integral) or isinstance(ignore_index, bool)
        ):
            raise TypeError("ignore_index must be an integer.")

        self.reduction = reduction
        self.ignore_index = None if ignore_index is None else int(ignore_index)

    def compute_output_shape(self, input_shape: Shape, **kwargs) -> Shape:
        """Return the label shape for unreduced loss."""
        return input_shape[:-1] if self.reduction == Reduction.NONE else ()

    def __call__(self, y_true: Tensor, y_pred: Tensor) -> Tensor:
        """
        Compute loss with classes on the last axis.

        Parameters
        ----------
        y_true : Tensor
            Integer labels with shape y_pred.shape[:-1].
        y_pred : Tensor
            Floating-point logits.

        Returns
        -------
        Tensor
            Loss in the logits dtype. A mean with no valid labels is zero.
        """
        if y_true.device != y_pred.device or (
            y_pred.device == "cuda" and y_true.data.device != y_pred.data.device
        ):
            raise RuntimeError("Device mismatch.")
        if not y_pred.ndim or not y_pred.shape[-1] or y_true.shape != y_pred.shape[:-1]:
            raise ValueError("Logits must have a nonempty class axis after the label axes.")
        if y_true.dtype.kind not in "iu":
            raise TypeError("Labels must be integers.")
        if y_pred.dtype.kind != "f":
            raise TypeError("Logits must be floating-point.")

        xp = get_xp(y_pred.data)
        device = y_pred.data.device if xp is not np else nullcontext()
        work_dtype = xp.float32 if y_pred.dtype.name == "float16" else y_pred.dtype
        reduction = self.reduction
        classes = y_pred.shape[-1]
        requires_grad = y_pred.requires_grad and is_grad_enabled()

        with device:
            labels = y_true.data.reshape(-1)
            logits = y_pred.data.reshape(-1, classes)
            valid = None

            if self.ignore_index is not None:
                info = np.iinfo(labels.dtype)

                if info.min <= self.ignore_index <= info.max:
                    valid = labels != self.ignore_index
                    labels = labels[valid]
                    logits = logits[valid]

            labels = labels.astype(xp.int64, copy=False)
            n = labels.size
            slopes = None

            if n:
                if bool(((labels < 0) | (labels >= classes)).any()):
                    raise ValueError("Label is out of range.")

                rows = xp.arange(n)
                shifted, exps, denom = _softmax_terms(logits.astype(work_dtype, copy=False), xp)
                losses = xp.log(denom[:, 0]) - shifted[rows, labels]

                if requires_grad:
                    slopes = exps / denom
                    slopes[rows, labels] -= 1
            else:
                losses = xp.empty(0, dtype=work_dtype)

            if reduction == Reduction.NONE:
                if valid is not None:
                    values = xp.zeros(y_true.size, dtype=work_dtype)
                    values[valid] = losses
                    losses = values

                data = losses.reshape(y_true.shape)
            elif reduction == Reduction.MEAN:
                dtype = xp.result_type(work_dtype, xp.float64)
                data = losses.mean(dtype=dtype) if n else xp.zeros((), dtype=work_dtype)
            elif reduction == Reduction.SUM:
                data = losses.sum()
            else:
                raise ValueError(f"Unsupported reduction: {reduction}")

            loss = Tensor(data.astype(y_pred.dtype, copy=False), device=y_pred.device, requires_grad=requires_grad)

        loss._loss_reduction = reduction

        if reduction == Reduction.MEAN:
            loss._loss_count = n

        if not requires_grad:
            return loss

        label_version = y_true._version

        def backward(grad: TensorData) -> TensorData:
            y_true._check_backward_version(label_version)
            with device:
                if slopes is None:
                    return xp.zeros(y_pred.shape, dtype=work_dtype)

                if reduction == Reduction.MEAN:
                    grad = grad / n
                elif reduction == Reduction.NONE:
                    grad = grad.reshape(-1)

                    if valid is not None:
                        grad = grad[valid]

                    grad = grad[:, None]

                weighted = slopes * grad
                if valid is None:
                    return weighted.reshape(y_pred.shape)

                values = xp.zeros((y_true.size, classes), dtype=weighted.dtype)
                values[valid] = weighted
                return values.reshape(y_pred.shape)

        return y_pred._link_transform_backward(loss, backward)
