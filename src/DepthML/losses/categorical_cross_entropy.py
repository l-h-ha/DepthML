from typing import Any

import numpy as np

from .base_loss import BaseLoss
from ..enums import Reduction

from depthtensor import Tensor, negative

###
###
###

EPSILON = 1e-7

class CategoricalCrossentropy(BaseLoss):
    """
    Compute cross-entropy from class probabilities.

    Parameters
    ----------
    name : str, optional
        Loss name.
    reduction : Reduction, optional
        Mean averages all entries. Sum adds all entries. None sums classes
        for each example.
    training : bool, optional
        Training mode.
    """

    def __init__(
        self,
        name: str = "categorical_crossentropy",
        reduction: Reduction = Reduction.MEAN,
        training: bool = True,
    ) -> None:
        super().__init__(name=name, training=training)
        self.reduction = reduction

    def compute_output_shape(
        self, input_shape: tuple[int, ...], **kwargs: Any
    ) -> tuple[int, ...]:
        if self.reduction == Reduction.NONE:
            return input_shape[:-1]

        return ()

    def __call__(self, y_true: Tensor, y_pred: Tensor) -> Tensor:
        """
        Compute cross-entropy with clipped probabilities.

        Parameters
        ----------
        y_true : Tensor
            Class weights along the last axis, typically one-hot labels.
        y_pred : Tensor
            Class probabilities. Must broadcast with `y_true`.

        Returns
        -------
        Tensor
            Scalar loss or one value per example.
        """
        if y_true.device != y_pred.device:
            raise RuntimeError("Device mismatch.")

        dtype = y_pred.dtype if y_pred.dtype.kind == "f" else "float64"
        work_dtype = "float32" if y_pred.dtype.name == "float16" else dtype
        probabilities = y_pred.clip(EPSILON, 1.0 - EPSILON, dtype=work_dtype)
        raw_loss = y_true * probabilities.log()

        if self.reduction == Reduction.MEAN:
            loss = raw_loss.mean()
        elif self.reduction == Reduction.SUM:
            loss = raw_loss.sum()
        elif self.reduction == Reduction.NONE:
            loss = raw_loss.sum(axis=-1)
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")

        loss = negative(loss, dtype=np.result_type(y_true.dtype, dtype))
        loss._loss_reduction = self.reduction
        return loss
