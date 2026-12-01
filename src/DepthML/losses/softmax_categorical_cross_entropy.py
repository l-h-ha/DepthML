from typing import Any

import numpy as np

from .base_loss import BaseLoss
from ..enums import Reduction
from ..utils import get_xp
from ..utils._grad import is_grad_enabled

from depthtensor import Function, Tensor, TensorData
from depthtensor._core.utils import _accumulate_operand_grad

###
###
###

def _softmax_terms(logits: TensorData, xp) -> tuple[TensorData, TensorData, TensorData]:
    with np.errstate(over="ignore"):
        shifted = logits - xp.max(logits, axis=-1, keepdims=True)

    exps = xp.exp(shifted)
    return shifted, exps, xp.sum(exps, axis=-1, keepdims=True)

###
###
###

class SoftmaxCCEFunc(Function):
    """
    Compute cross-entropy from log-softmax values.
    """

    def link(
        self,
        L: Tensor,
        y_true: Tensor,
        y_pred: Tensor,
        log_probs: TensorData,
        probs: TensorData | None,
        reduction: Reduction,
        n: int,
    ) -> None:
        xp = get_xp(log_probs)
        versions = (y_true._version, y_pred._version)
        grad_true = y_true.requires_grad

        def grad_fn() -> None:
            if (y_true._version, y_pred._version) != versions:
                raise RuntimeError("A saved operand was modified by an in-place operation.")

            if L.grad is None:
                L.zero_grad()

            grad = L.grad
            if reduction == Reduction.NONE:
                grad = grad[..., None]
            elif reduction == Reduction.MEAN and n:
                grad = grad / n

            if probs is not None and y_pred.requires_grad:
                dtype = xp.float32 if y_true.dtype.name == "float16" else None
                total = xp.sum(y_true.data, axis=-1, keepdims=True, dtype=dtype)
                _accumulate_operand_grad(y_pred, grad * (probs * total - y_true.data))

            if grad_true and y_true.requires_grad:
                _accumulate_operand_grad(y_true, -grad * log_probs)

        L.prev = tuple(x for x in (y_true, y_pred) if x.requires_grad)
        L.grad_fn = grad_fn

    def __call__(self, y_true: Tensor, y_pred: Tensor, reduction: Reduction) -> Tensor:
        if y_true.device != y_pred.device:
            raise RuntimeError("Device mismatch.")

        if not y_true.ndim or not y_pred.ndim or y_true.shape[-1] != y_pred.shape[-1]:
            raise ValueError("Targets and logits must have matching class axes.")

        xp = get_xp(y_pred.data)
        dtype = y_pred.dtype if y_pred.dtype.kind == "f" else xp.dtype("float64")
        work_dtype = xp.float32 if dtype.name == "float16" else dtype
        logits = y_pred.data.astype(work_dtype, copy=False)

        shifted, exps, denom = _softmax_terms(logits, xp)
        log_probs = shifted - xp.log(denom)

        weighted_log_probs = y_true.data * xp.where(y_true.data == 0, 0, log_probs)
        loss_per_example = -xp.sum(weighted_log_probs, axis=-1)

        if reduction == Reduction.MEAN:
            loss_data = xp.mean(loss_per_example)
        elif reduction == Reduction.SUM:
            loss_data = xp.sum(loss_per_example)
        elif reduction == Reduction.NONE:
            loss_data = loss_per_example
        else:
            raise ValueError(f"Unsupported reduction: {reduction}")

        loss_data = loss_data.astype(xp.result_type(y_true.dtype, dtype), copy=False)
        requires_grad = is_grad_enabled() and (y_true.requires_grad or y_pred.requires_grad)
        L = Tensor(loss_data, requires_grad=requires_grad, device=y_pred.device)

        if requires_grad:
            probs = exps / denom if y_pred.requires_grad else None
            self.link(L, y_true, y_pred, log_probs, probs, reduction, loss_per_example.size)

        return L

###
###
###

softmax_cce_op = SoftmaxCCEFunc()

class SoftmaxCategoricalCrossentropy(BaseLoss):
    """
    Compute cross-entropy from unnormalized logits.

    Parameters
    ----------
    name : str, optional
        Loss name.
    reduction : Reduction, optional
        Sum, mean, or no reduction over examples.
    training : bool, optional
        Training mode.
    """

    def __init__(
        self,
        name: str = "softmax_categorical_crossentropy",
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
        Compute cross-entropy using log-softmax.

        Parameters
        ----------
        y_true : Tensor
            Class weights along the last axis, typically one-hot labels.
        y_pred : Tensor
            Logits with the same class count as `y_true`. Leading axes broadcast.

        Returns
        -------
        Tensor
            Scalar loss or one value per example.
        """
        loss = softmax_cce_op(y_true, y_pred, reduction=self.reduction)
        loss._loss_reduction = self.reduction
        return loss
