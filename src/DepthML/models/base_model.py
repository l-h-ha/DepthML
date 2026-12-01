from __future__ import annotations
from collections.abc import Callable, Iterable

from depthtensor import Device, Tensor
from depthtensor._core.utils import tensordata_to_device

from ..enums import Reduction
from ..layers import BaseLayer
from ..losses.mean_squared_error import _evaluation_batch_size
from ..typing import OptimizerLike
from ..utils._grad import HAS_GRAD_MODE

###
###
###

class BaseModel(BaseLayer):
    """Base layer with an optional optimizer."""

    def __init__(self, name: str = "model", training: bool = True) -> None:
        """
        Set the model name and training mode.

        Parameters
        ----------
        name : str, optional
            Model name.
        training : bool, optional
            Whether training is enabled.
        """
        super().__init__(name=name, training=training)
        self.optimizer: OptimizerLike | None = None

    def use(self, optimizer: OptimizerLike) -> BaseModel:
        """
        Attach an optimizer.

        Parameters
        ----------
        optimizer : OptimizerLike
            Optimizer for the model parameters.

        Returns
        -------
        BaseModel
            This model.
        """
        self.optimizer = optimizer
        return self

    def to(self, device: Device) -> BaseModel:
        """
        Move model tensors to a device in place.

        Parameters
        ----------
        device : {"cpu", "cuda"}
            Destination device. For an unbuilt model, use it for the next build.

        Returns
        -------
        BaseModel
            This model. Existing parameter references stay valid.

        Notes
        -----
        Gradients and model buffers move too. Optimizers reset their buffers
        when they first update a parameter on the new device.
        """
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'.")

        moved = {}
        transfers = []

        for tensor in self._state_tensors(require_built=False).values():
            if tensor.device == device:
                continue

            if not HAS_GRAD_MODE:
                raise RuntimeError("Install the current DepthTensor build to move model tensors.")

            key = id(tensor.data)

            if key not in moved:
                moved[key] = tensordata_to_device(tensor.data, device)

            grad = None if tensor.grad is None else tensordata_to_device(tensor.grad, device)
            transfers.append((tensor, moved[key], grad))

        for tensor, data, grad in transfers:
            tensor._replace_data(data, move_leaf=True)
            tensor.grad = grad

        for _, block in self._module_paths():
            if isinstance(block, BaseModel) or "device" in vars(block):
                block.device = device

        return self

    ###
    ###
    ###

    def evaluate(
        self,
        batches: Iterable[tuple[Tensor, Tensor]],
        loss_fn: Callable[[Tensor, Tensor], Tensor],
        *,
        reduction: Reduction | None = None,
    ) -> float:
        """
        Evaluate batches and loss callbacks with training mode off.

        Parameters
        ----------
        batches : iterable of (Tensor, Tensor)
            Input and target batches with the same number of rows.
        loss_fn : callable
            Take targets and predictions and return a scalar tensor.
        reduction : Reduction, optional
            Combine batch losses by mean or sum. Set `Reduction.SUM` for a
            custom loss that returns a sum.

        Returns
        -------
        float
            Mean loss weighted by samples or valid labels, or total loss for `Reduction.SUM`.

        Notes
        -----
        Mean squared error broadcasts features within each sample.
        """
        if reduction is not None and reduction not in (Reduction.MEAN, Reduction.SUM):
            raise ValueError("Evaluation reduction must be mean or sum.")

        default_reduction = getattr(loss_fn, "reduction", Reduction.MEAN)
        sum_losses = None
        result = 0.0
        samples = 0
        terms = 0

        with self._training_mode(False):
            for x, y in batches:
                if x.ndim == 0 or y.ndim == 0:
                    raise ValueError("Inputs and targets must have a batch axis.")

                count = x.shape[0]

                if y.shape[0] != count:
                    raise ValueError("Input and target batches must have the same number of rows.")

                if count == 0:
                    continue

                prediction = self(x)
                token = _evaluation_batch_size.set(count)

                try:
                    loss = loss_fn(y, prediction)
                finally:
                    _evaluation_batch_size.reset(token)

                if loss.ndim != 0:
                    raise ValueError("Evaluation loss must be a scalar.")

                batch_reduction = reduction or getattr(loss, "_loss_reduction", default_reduction)
                sum_batch = batch_reduction == Reduction.SUM

                if sum_losses is not None and sum_losses != sum_batch:
                    raise ValueError("Evaluation loss reduction changed between batches.")

                sum_losses = sum_batch

                value = loss.item()
                n = getattr(loss, "_loss_count", count)
                del loss, prediction

                samples += count
                if sum_losses:
                    result += value
                elif n:
                    terms += n
                    weight = n / terms
                    result = (1 - weight) * result + weight * value

        if samples == 0:
            raise ValueError("Evaluation requires at least one sample.")

        return result
